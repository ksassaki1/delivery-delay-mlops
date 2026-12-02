from datetime import date, timedelta
from hashlib import file_digest
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from .config import CATEGORICAL_FEATURES, DAILY_REVIEW_LIMIT, MODEL_FEATURES, NUMERIC_FEATURES, business_midnight
from .explain import explain, log_explanation
from .ranking import ranking_metrics
from .storage import atomic_output, write_json
from .tracking import experiment_id


def temporal_splits(
    features: pd.DataFrame, validation_start: date, test_start: date, label_lag_days: int
) -> dict[str, pd.DataFrame]:
    label_lag = timedelta(days=label_lag_days)
    if label_lag_days < 0 or validation_start >= test_start - label_lag:
        raise ValueError("Deixe um intervalo de validação entre o início da validação e a janela de maturação do teste.")

    day = pd.to_datetime(features["order_date"]).dt.date
    splits = {
        "train": features.loc[day < validation_start - label_lag],
        "validation": features.loc[(day >= validation_start) & (day < test_start - label_lag)],
        "test": features.loc[day >= test_start],
    }
    for split_name, split in splits.items():
        if split.empty:
            raise ValueError(f"O recorte {split_name} está vazio. Confira as datas e a janela de maturação.")
        if split["delivered_at"].isna().any() or split["is_late"].isna().any():
            raise ValueError(f"Há pedidos sem desfecho no recorte {split_name}. Use coortes completas no backtest.")
        if split["is_late"].nunique() < 2:
            raise ValueError(f"O recorte {split_name} precisa ter pedidos pontuais e atrasados.")

    for split_name, cutoff in (("train", validation_start), ("validation", test_start)):
        if (splits[split_name]["delivered_at"] >= business_midnight(cutoff)).any():
            raise ValueError(f"O recorte {split_name} contém desfechos indisponíveis em {cutoff}. Aumente a janela de maturação.")
    return splits


def model_candidates(seed: int) -> dict[str, Pipeline]:
    classifiers = {
        "logistic_regression": LogisticRegression(C=1.0, max_iter=600, random_state=seed),
        "xgboost": XGBClassifier(
            n_estimators=220, max_depth=4, learning_rate=0.045, min_child_weight=12,
            subsample=0.85, colsample_bytree=0.9, reg_lambda=2.0, base_score=0.25,
            objective="binary:logistic", eval_metric="logloss", tree_method="hist",
            device="cpu", n_jobs=2, random_state=seed,
        ),
    }
    models = {}
    for name, classifier in classifiers.items():
        preprocessing = ColumnTransformer([
            ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
            ("numeric", StandardScaler() if name == "logistic_regression" else "passthrough", NUMERIC_FEATURES),
        ], verbose_feature_names_out=False)
        models[name] = Pipeline([("preprocessing", preprocessing), ("classifier", classifier)])
    return models


def model_requirements(name: str) -> list[str]:
    packages = ["mlflow", "scikit-learn", "numpy", "pandas", "skops"]
    if name == "xgboost":
        try:
            version("xgboost-cpu")
        except PackageNotFoundError:
            packages.append("xgboost")
        else:
            packages.append("xgboost-cpu")
    return [f"{package}=={version(package)}" for package in packages]


def train_and_backtest(
    work_dir: Path, validation_start: date, test_start: date, label_lag_days: int, seed: int
) -> dict:
    features_path = work_dir / "features.parquet"
    features = pd.read_parquet(features_path).sort_values(["confirmed_at", "order_id"], ignore_index=True)
    splits = temporal_splits(features, validation_start, test_start, label_lag_days)
    train, validation, test = (splits[key] for key in ("train", "validation", "test"))
    train_inputs = train[MODEL_FEATURES]
    models = model_candidates(seed)
    limit = DAILY_REVIEW_LIMIT

    validation_metrics = {}
    daily_tables = []
    for name, model in models.items():
        model.fit(train_inputs, train["is_late"])
        scores = model.predict_proba(validation[MODEL_FEATURES])[:, 1]
        metrics, daily = ranking_metrics(validation, scores, limit)
        validation_metrics[name] = metrics
        daily_tables.append(daily.assign(split="validation", method=name))

    selected = max(models, key=lambda name: (
        validation_metrics[name]["recall_at_k"], validation_metrics[name]["average_precision"]
    ))
    rule = "least_promise_slack"
    metrics, daily = ranking_metrics(validation, -validation["promise_slack_hours"].to_numpy(), limit)
    validation_metrics[rule] = metrics
    daily_tables.append(daily.assign(split="validation", method=rule))

    with features_path.open("rb") as source:
        features_sha256 = file_digest(source, "sha256").hexdigest()
    common_params = {
        "seed": seed,
        "daily_review_limit": limit,
        "validation_start": validation_start.isoformat(),
        "test_start": test_start.isoformat(),
        "label_lag_days": label_lag_days,
        "features_sha256": features_sha256,
        **{f"{split}_rows": len(frame) for split, frame in splits.items()},
    }
    experiment = experiment_id(work_dir)
    test_metrics = {}
    manifest = {}
    test_inputs = test[MODEL_FEATURES]
    shap_sample = test_inputs.sample(n=min(600, len(test_inputs)), random_state=seed)
    for name in (*models, rule):
        model = models.get(name)
        scores = -test["promise_slack_hours"].to_numpy() if model is None else model.predict_proba(test_inputs)[:, 1]
        metrics, daily = ranking_metrics(test, scores, limit)
        test_metrics[name] = metrics
        daily_tables.append(daily.assign(split="test", method=name))
        with mlflow.start_run(
            experiment_id=experiment,
            run_name=name,
            tags={"selected_on_validation": str(name == selected).lower()},
        ) as run:
            mlflow.log_params(common_params)
            mlflow.log_metrics({f"validation_{key}": value for key, value in validation_metrics[name].items()})
            mlflow.log_metrics({f"test_{key}": value for key, value in metrics.items()})
            mlflow.log_text(daily.to_csv(index=False), "backtest/test_daily.csv")
            if model is None:
                continue

            mlflow.log_params({key: value for key, value in model.named_steps["classifier"].get_params().items() if value is not None})
            example = train_inputs.head(5).astype({column: "float64" for column in NUMERIC_FEATURES})
            trusted_types = ["xgboost.core.Booster", "xgboost.sklearn.XGBClassifier"] if name == "xgboost" else []
            logged_model = mlflow.sklearn.log_model(
                sk_model=model, name=name, input_example=example,
                signature=infer_signature(example, model.predict_proba(example)),
                pyfunc_predict_fn="predict_proba", pip_requirements=model_requirements(name),
                serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_SKOPS,
                skops_trusted_types=trusted_types,
            )
            background = None
            if name == "logistic_regression":
                background = model.named_steps["preprocessing"].transform(train_inputs).mean(axis=0).tolist()
                mlflow.log_dict({"background_mean": background}, "shap/background.json")
            log_explanation(explain(model, shap_sample, background))

            if name == selected:
                manifest = {
                    "model_name": name,
                    "model_uri": logged_model.model_uri,
                    "run_id": run.info.run_id,
                    "available_from": test_start.isoformat(),
                    "daily_review_limit": limit,
                    "shap_background": background,
                }

    report = {
        "selected_model": selected,
        **common_params,
        "validation": validation_metrics,
        "test": test_metrics,
    }
    with atomic_output(work_dir / "backtest_daily.csv") as output:
        pd.concat(daily_tables, ignore_index=True).to_csv(output, index=False)
    write_json(report, work_dir / "backtest.json")
    write_json(manifest, work_dir / "model.json")
    return report
