import argparse
from pathlib import Path

from .environment import ROOT, local_caches


def main() -> None:
    local_caches()
    parser = argparse.ArgumentParser(description="Independent e-means versus k-means study")
    commands = parser.add_subparsers(dest="command", required=True)
    images = commands.add_parser("prepare-images")
    images.add_argument("--train-per-class", type=int, default=500)
    images.add_argument("--eval-per-class", type=int, default=200)
    images.add_argument("--threads", type=int, default=4)
    run = commands.add_parser("run")
    run.add_argument("--suite", choices=["smoke", "synthetic", "scale", "all"], default="all")
    run.add_argument("--output", type=Path, default=ROOT / "results" / "cpu")
    run.add_argument("--seeds", type=int, default=10)
    run.add_argument("--seed-offset", type=int, default=0)
    run.add_argument("--threads", type=int, default=4)
    run.add_argument(
        "--initializations",
        nargs="+",
        choices=["random", "kmeans++"],
        default=["random", "kmeans++"],
    )
    run.add_argument("--include-oracle", action="store_true")
    run.add_argument("--resume", action="store_true")
    run.add_argument("--datasets", nargs="+")
    run.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    run.add_argument("--gpu-backend", choices=["native", "triton"], default="native")
    report = commands.add_parser("report")
    report.add_argument("output", type=Path)
    commands.add_parser("doctor")
    curation = commands.add_parser("curate")
    curation.add_argument("--output", type=Path, default=ROOT / "results" / "curation")
    curation.add_argument("--seeds", type=int, default=5)
    curation.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    curation.add_argument("--threads", type=int, default=4)
    curation.add_argument("--gpu-backend", choices=["native", "triton"], default="native")
    args = parser.parse_args()
    if args.command == "prepare-images":
        from .vision import prepare_images

        prepare_images(args.train_per_class, args.eval_per_class, args.threads)
    elif args.command == "run":
        from .experiment import run_study
        from .report import generate_report

        run_study(
            args.output,
            args.suite,
            args.seeds,
            args.seed_offset,
            args.threads,
            args.initializations,
            args.include_oracle,
            args.resume,
            args.datasets,
            args.device,
            args.gpu_backend,
        )
        generate_report(args.output)
    elif args.command == "report":
        from .report import generate_report

        generate_report(args.output)
    elif args.command == "curate":
        from .curation import run_curation

        run_curation(args.output, args.seeds, args.device, args.threads, args.gpu_backend)
    else:
        import json

        from .environment import environment

        print(json.dumps(environment(), indent=2))


if __name__ == "__main__":
    main()
