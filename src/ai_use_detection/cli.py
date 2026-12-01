"""CLI keeps dataset, training and evaluation tasks separate and reviewable."""

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="AI Use Detection experiment tools")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Prepare labeled WAV/video source manifest")
    prepare.add_argument("manifest")
    prepare.add_argument("output")
    prepare.add_argument("--kind", choices=["audio", "video"], required=True)
    split = commands.add_parser("split", help="Split by identity/source group")
    split.add_argument("manifest")
    split.add_argument("output")
    split.add_argument("--seed", type=int, default=42)
    train_parser = commands.add_parser("train", help="Train using train/validation only")
    train_parser.add_argument("manifest")
    train_parser.add_argument("output")
    train_parser.add_argument("--kind", choices=["audio", "video"], required=True)
    train_parser.add_argument("--epochs", type=int, default=10)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument("--loss", choices=["cross_entropy", "focal"], default="cross_entropy")
    train_parser.add_argument("--weighted-sampler", action="store_true")
    train_parser.add_argument("--batch-size", type=int, default=1)
    train_parser.add_argument("--cache-features", action="store_true")
    train_parser.add_argument("--cpu-threads", type=int, default=4)
    evaluate_parser = commands.add_parser("evaluate", help="Evaluate held-out test data")
    evaluate_parser.add_argument("manifest")
    evaluate_parser.add_argument("checkpoint")
    evaluate_parser.add_argument("output")
    benchmark = commands.add_parser("benchmark", help="Synthetic latency and robustness checks")
    benchmark.add_argument("--iterations", type=int, default=100)
    benchmark.add_argument("--output", default="reports/benchmark.json")
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            from ai_use_detection.training.prepare import prepare_manifest

            print(prepare_manifest(args.manifest, args.output, args.kind))
        elif args.command == "split":
            from ai_use_detection.training.data import read_manifest, split_groups

            rows = split_groups(read_manifest(args.manifest), args.seed)
            output = Path(args.output)
            if output.exists():
                raise FileExistsError(output)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(rows, indent=2), encoding="utf-8")
            print(output)
        elif args.command == "train":
            from ai_use_detection.training.engine import train

            print(
                json.dumps(
                    train(
                        args.manifest,
                        args.kind,
                        args.output,
                        args.epochs,
                        args.seed,
                        args.loss,
                        args.weighted_sampler,
                        args.batch_size,
                        args.cache_features,
                        args.cpu_threads,
                    ),
                    indent=2,
                )
            )
        elif args.command == "evaluate":
            from ai_use_detection.training.engine import evaluate

            print(json.dumps(evaluate(args.manifest, args.checkpoint, args.output), indent=2))
        else:
            from ai_use_detection.evaluation.benchmark import run_benchmark

            result = run_benchmark(args.iterations)
            output = Path(args.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(result, indent=2), encoding="utf-8")
            print(json.dumps(result, indent=2))
    except (ValueError, OSError, KeyError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
