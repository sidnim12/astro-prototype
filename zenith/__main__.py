import argparse
import json
from pathlib import Path

from .config import ModelConfig
from .data import load_dataset
from .evaluation import backtest
from .pipeline import evaluate_saved_actuals, history_fingerprint, predict_batch, write_json
from .synthetic import prepare


def main():
    parser = argparse.ArgumentParser(description="Zenith RT-04 deterministic launch forecasting prototype")
    parser.add_argument("command", choices=["convert", "prepare", "backtest", "predict", "evaluate", "demo", "validate", "backtest-plus", "predict-plus", "check-submission"])
    parser.add_argument("--data", default="data/synthetic")
    parser.add_argument("--output", default="outputs/demo")
    parser.add_argument("--adapter", help="Explicit canonical column/file mapping JSON")
    parser.add_argument("--config", help="ModelConfig JSON overrides; used when fitting")
    parser.add_argument("--boundaries", help="JSON with tune_start, calibration_start, test_start, test_end")
    parser.add_argument("--actuals", help="Evaluation-only new-SKU weekly actuals; never read by predict")
    parser.add_argument("--seed", default=404, type=int)
    parser.add_argument("--source", default="../data", help="convert: folder with the RT-04 CSV files")
    parser.add_argument("--format", default="team", choices=["team", "official"],
                        help="convert: team = our generator's files, official = the ZENITH '26 pack (data/ folder)")
    parser.add_argument("--submission", help="check-submission: path to R4_predictions.csv")
    parser.add_argument("--workers", default=6, type=int, help="backtest-plus/predict-plus: parallel processes")
    args = parser.parse_args()
    if args.command == "convert":
        from .rt04 import convert
        if args.format == "official":
            from .saffron import convert
        print(json.dumps(convert(args.source, args.data), indent=2))
        return
    if args.command == "check-submission":
        import pandas as pd
        from .scoring import check_submission
        sub_path = Path(args.submission or Path(args.output) / "submission" / "R4_predictions.csv")
        ids = load_dataset(args.data, args.adapter).new.sku_id.astype(str).tolist()
        problems = check_submission(pd.read_csv(sub_path, dtype={"sku_id": str}), ids)
        print("\n".join(problems) if problems else f"{sub_path}: {len(ids) * 8} rows OK. Ready to submit.")
        raise SystemExit(1 if problems else 0)
    if args.command in ("backtest-plus", "predict-plus"):
        from . import hybrid
        if args.command == "backtest-plus":
            bounds = json.loads(Path(args.boundaries).read_text(encoding="utf-8")) if args.boundaries else None
            hybrid.run_backtest(args.data, args.output, args.workers, bounds)
        else:
            hybrid.run_predict(args.data, args.output, args.workers)
        return
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if args.command in ("prepare", "demo"):
        print(json.dumps(prepare(args.data, args.seed), indent=2))
        if args.command == "prepare":
            return
    dataset = load_dataset(args.data, args.adapter)
    print(f"Data: {dataset.manifest['data_source']}; historical={len(dataset.history)}, complete={len(dataset.curves)}, new={len(dataset.new)}")
    write_json(output / "data_audit.json", dataset.audit)
    if args.command == "validate":
        print(json.dumps(dataset.audit, indent=2))
        return
    artifact_path = output / "model.json"
    if args.command in ("backtest", "demo"):
        config = ModelConfig(**json.loads(Path(args.config).read_text(encoding="utf-8"))) if args.config else ModelConfig()
        boundaries = json.loads(Path(args.boundaries).read_text(encoding="utf-8")) if args.boundaries else None
        artifact, evidence = backtest(dataset, config, boundaries)
        artifact["history_sha256"] = history_fingerprint(dataset)
        write_json(artifact_path, artifact)
        evidence.to_csv(output / "backtest_orders.csv", index=False)
        print(f"Backtest KNN WAPE: {artifact['test_results']['knn']['wape']:.4f}")
    if args.command in ("predict", "demo"):
        artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
        metrics = predict_batch(dataset, artifact, output)
        print("Batch acceptance:", json.dumps(metrics["acceptance"]))
    if args.command in ("evaluate", "demo"):
        actuals = args.actuals
        if args.command == "demo":
            actuals = str(Path(args.data) / "evaluation_only" / "new_actuals.csv")
        if not actuals:
            parser.error("evaluate requires --actuals; labels are never inferred automatically")
        result = evaluate_saved_actuals(dataset, output, actuals)
        print("New batch evaluation:", json.dumps(result, indent=2))
    print(f"Saved outputs: {output.resolve()}")


if __name__ == "__main__":
    main()
