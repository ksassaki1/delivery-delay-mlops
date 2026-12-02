import argparse
from datetime import date, timedelta
from pathlib import Path

from .config import (
    DEFAULT_END,
    DEFAULT_LABEL_LAG_DAYS,
    DEFAULT_ORDER_COUNT,
    DEFAULT_SEED,
    DEFAULT_START,
    DEFAULT_TEST_START,
    DEFAULT_VALIDATION_START,
)


def generation_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--orders", type=int, default=DEFAULT_ORDER_COUNT, help="Quantidade de pedidos.")
    parser.add_argument("--start", type=date.fromisoformat, default=DEFAULT_START, help="Primeira data de confirmação.")
    parser.add_argument("--end", type=date.fromisoformat, default=DEFAULT_END, help="Fim exclusivo das confirmações.")


def training_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--validation-start", type=date.fromisoformat, default=DEFAULT_VALIDATION_START)
    parser.add_argument("--test-start", type=date.fromisoformat, default=DEFAULT_TEST_START)
    parser.add_argument("--label-lag-days", type=int, default=DEFAULT_LABEL_LAG_DAYS,
                        help="Dias reservados para maturar rótulos antes dos cortes.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Previsão de atrasos e ranking diário de pedidos.")
    parser.add_argument("--work-dir", type=Path, default=Path("run"), help="Diretório dos dados e resultados locais.")
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate", help="Gera o Parquet com pedidos sintéticos.")
    commands.add_parser("build-features", help="Calcula features e rótulos para o backtest.")
    train = commands.add_parser("train", help="Compara modelos e registra resultados no MLflow.")
    score = commands.add_parser("score", help="Gera o CSV de prioridades de um dia.")
    pipeline = commands.add_parser("pipeline", help="Executa o fluxo completo.")

    generation_arguments(generate)
    generation_arguments(pipeline)
    training_arguments(train)
    training_arguments(pipeline)
    for command in (generate, train, pipeline):
        command.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Semente da geração ou do treino.")
    score.add_argument("--orders-file", type=Path, help="Parquet de pedidos e histórico. Padrão em work-dir/orders.parquet.")
    score.add_argument("--date", type=date.fromisoformat, required=True, help="Data das confirmações em São Paulo.")
    pipeline.add_argument("--date", type=date.fromisoformat, help="Data a pontuar. Padrão no último dia simulado.")
    args = parser.parse_args()

    work_dir = args.work_dir.resolve()
    orders_path = work_dir / "orders.parquet"
    try:
        if args.command in ("generate", "pipeline"):
            from .data import generate_orders

            count = generate_orders(orders_path, args.orders, args.start, args.end, args.seed)
            print(f"{count:,} pedidos sintéticos em {orders_path}", flush=True)

        if args.command in ("build-features", "pipeline"):
            from .features import export_features

            features_path = work_dir / "features.parquet"
            count = export_features(orders_path, features_path)
            print(f"{count:,} pedidos com features em {features_path}", flush=True)

        if args.command in ("train", "pipeline"):
            from .training import train_and_backtest

            report = train_and_backtest(work_dir, args.validation_start, args.test_start, args.label_lag_days, args.seed)
            name = report["selected_model"]
            result = report["test"][name]
            print(f"A validação selecionou {name}. No teste, capturou {result['captured_delays']:,} de "
                  f"{result['total_delays']:,} atrasos ({result['recall_at_k']:.2%}).", flush=True)
            print(f"Métricas em {work_dir / 'backtest.json'}", flush=True)

        if args.command in ("score", "pipeline"):
            from .batch import export_priorities

            if args.command == "score":
                path, count = export_priorities(work_dir, args.orders_file or orders_path, args.date)
            else:
                path, count = export_priorities(work_dir, orders_path, args.date or args.end - timedelta(days=1))
            print(f"{count} pedidos prioritários em {path}", flush=True)
    except (FileNotFoundError, ValueError) as error:
        parser.exit(2, f"Erro: {error}\n")


if __name__ == "__main__":
    main()
