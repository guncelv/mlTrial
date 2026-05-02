"""Two-agent ML orchestrator.

Runs the Builder agent to generate a machine-learning pipeline
covering five prominent algorithms, then runs the Reviewer agent to
validate the code and execute it against a publicly accessible
dataset (UCI Iris).

Usage:
    python main.py [--out-dir build] [--min-accuracy 0.8]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from agents import BuilderAgent, ReviewerAgent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Two-agent ML orchestrator")
    parser.add_argument(
        "--out-dir",
        default="build",
        help="Directory for generated script and downloaded dataset",
    )
    parser.add_argument(
        "--min-accuracy",
        type=float,
        default=0.80,
        help="Minimum per-model accuracy the reviewer will accept",
    )
    parser.add_argument(
        "--dataset-url",
        default=None,
        help="Optional override for the public dataset URL",
    )
    parser.add_argument(
        "--target",
        default="species",
        help="Target column for the downloaded dataset",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(name)s %(levelname)s: %(message)s",
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    builder = BuilderAgent()
    print("Builder agent:")
    print(builder.describe())
    script_path = builder.build(out_dir / "ml_pipeline.py")
    print(f"\nGenerated ML pipeline at: {script_path}\n")

    reviewer_kwargs = {"min_accuracy": args.min_accuracy, "target_column": args.target}
    if args.dataset_url:
        reviewer_kwargs["dataset_url"] = args.dataset_url
    reviewer = ReviewerAgent(**reviewer_kwargs)
    print("Reviewer agent:")
    print(reviewer.describe())
    report = reviewer.review(script_path, work_dir=out_dir)

    print("\n=== Review report ===")
    print(json.dumps(report.to_dict(), indent=2, default=str))

    print("\n=== Conclusion ===")
    if report.success:
        print("Reviewer validated the generated pipeline against the public dataset.")
        return 0
    print("Reviewer flagged issues; see recommendations above.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
