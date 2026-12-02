from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
import mlflow
import numpy as np
import pandas as pd
import shap
from matplotlib import pyplot as plt
from sklearn.pipeline import Pipeline

matplotlib.use("Agg")


def explain(model: Pipeline, inputs: pd.DataFrame, background: list[float] | None) -> shap.Explanation:
    preprocessing = model.named_steps["preprocessing"]
    values = preprocessing.transform(inputs)
    feature_names = preprocessing.get_feature_names_out().tolist()
    classifier = model.named_steps["classifier"]
    if background is None:
        explainer = shap.TreeExplainer(classifier, model_output="raw")
    else:
        masker = shap.maskers.Independent(np.array([background]))
        explainer = shap.LinearExplainer(classifier, masker)
    explanation = explainer(values)
    return shap.Explanation(
        values=explanation.values, base_values=explanation.base_values, data=values, feature_names=feature_names
    )


def log_explanation(explanation: shap.Explanation) -> None:
    importance = pd.DataFrame({
        "feature": explanation.feature_names,
        "mean_abs_shap_log_odds": np.abs(explanation.values).mean(axis=0),
    }).sort_values("mean_abs_shap_log_odds", ascending=False)
    mlflow.log_text(importance.to_csv(index=False), "shap/importance.csv")

    with TemporaryDirectory() as directory:
        plot_path = Path(directory) / "summary.png"
        shap.plots.beeswarm(explanation, max_display=12, show=False, group_remaining_features=False)
        plt.savefig(plot_path, dpi=145, bbox_inches="tight")
        plt.close()
        mlflow.log_artifact(str(plot_path), artifact_path="shap")
