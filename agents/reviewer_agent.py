"""Reviewer agent.

The Reviewer agent inspects the code produced by :class:`BuilderAgent`,
downloads a publicly accessible dataset, executes the script against
that dataset, parses the emitted JSON report, and validates the
reported metrics. When it detects issues it emits human-readable
recommendations and, where safe, applies lightweight auto-fixes
before retrying.
"""

from __future__ import annotations

import ast
import json
import logging
import os
import re
import subprocess
import sys
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


logger = logging.getLogger(__name__)


# Public Iris dataset hosted by UCI. The Iris dataset is a canonical
# publicly-accessible tabular classification benchmark.
_DEFAULT_DATASET_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data"
)
_DEFAULT_DATASET_COLUMNS = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
    "species",
]
_DEFAULT_TARGET = "species"


@dataclass
class ReviewReport:
    """Structured output of a review run."""

    static_issues: List[str] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)
    fixes_applied: List[str] = field(default_factory=list)
    dataset_path: Optional[str] = None
    stdout: str = ""
    stderr: str = ""
    exit_code: Optional[int] = None
    metrics: Dict[str, Dict[str, float]] = field(default_factory=dict)
    summary: Dict[str, Any] = field(default_factory=dict)
    success: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "success": self.success,
            "exit_code": self.exit_code,
            "dataset_path": self.dataset_path,
            "static_issues": self.static_issues,
            "recommendations": self.recommendations,
            "fixes_applied": self.fixes_applied,
            "summary": self.summary,
            "metrics": self.metrics,
        }


@dataclass
class ReviewerAgent:
    """Agent that validates and executes a generated ML pipeline."""

    dataset_url: str = _DEFAULT_DATASET_URL
    dataset_columns: List[str] = field(
        default_factory=lambda: list(_DEFAULT_DATASET_COLUMNS)
    )
    target_column: str = _DEFAULT_TARGET
    min_accuracy: float = 0.80
    max_retries: int = 2
    required_algorithms: List[str] = field(
        default_factory=lambda: [
            "logistic_regression",
            "svm",
            "knn",
            "random_forest",
            "xgboost",
        ]
    )

    def describe(self) -> str:
        return (
            "ReviewerAgent\n-------------\n"
            "Reviews generated ML code, downloads a public dataset, runs\n"
            "the pipeline end-to-end, and validates metrics.\n"
            f"Dataset URL: {self.dataset_url}\n"
            f"Target column: {self.target_column}\n"
            f"Minimum accuracy per model: {self.min_accuracy}"
        )

    # ------------------------------------------------------------------
    # Static analysis
    # ------------------------------------------------------------------
    def static_check(self, script_path: Path) -> List[str]:
        issues: List[str] = []
        source = script_path.read_text(encoding="utf-8")
        try:
            tree = ast.parse(source)
        except SyntaxError as exc:
            issues.append(f"SyntaxError at line {exc.lineno}: {exc.msg}")
            return issues

        imports = {
            alias.name.split(".")[0]
            for node in ast.walk(tree)
            if isinstance(node, ast.Import)
            for alias in node.names
        } | {
            node.module.split(".")[0]
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module
        }
        required_imports = {"pandas", "numpy", "sklearn"}
        missing_imports = required_imports - imports
        if missing_imports:
            issues.append(
                f"Missing required imports: {sorted(missing_imports)}"
            )

        for algo in self.required_algorithms:
            if algo not in source:
                issues.append(f"Algorithm identifier '{algo}' not referenced in script")

        if "train_test_split" not in source:
            issues.append("train_test_split is not used; evaluation may be invalid")
        if "RESULTS_JSON_BEGIN" not in source:
            issues.append("Script is missing the RESULTS_JSON_BEGIN marker")
        return issues

    # ------------------------------------------------------------------
    # Dataset acquisition
    # ------------------------------------------------------------------
    def fetch_dataset(self, destination: Path) -> Path:
        """Download the public dataset to ``destination`` and return the path."""
        destination.parent.mkdir(parents=True, exist_ok=True)
        logger.info("Downloading dataset from %s", self.dataset_url)
        req = urllib.request.Request(
            self.dataset_url, headers={"User-Agent": "mlTrial-ReviewerAgent/1.0"}
        )
        with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310
            raw = resp.read().decode("utf-8", errors="replace")

        # UCI serves iris.data as a headerless CSV that may contain trailing
        # blank lines. Normalise to a proper CSV with a header row.
        lines = [ln for ln in raw.splitlines() if ln.strip()]
        header = ",".join(self.dataset_columns)
        destination.write_text(header + "\n" + "\n".join(lines) + "\n", encoding="utf-8")
        logger.info("Wrote dataset (%d rows) to %s", len(lines), destination)
        return destination

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------
    def _run_script(self, script_path: Path, dataset_path: Path) -> subprocess.CompletedProcess:
        cmd = [
            sys.executable,
            str(script_path),
            "--data",
            str(dataset_path),
            "--target",
            self.target_column,
        ]
        logger.info("Executing: %s", " ".join(cmd))
        return subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
            env={**os.environ, "PYTHONWARNINGS": "ignore"},
        )

    @staticmethod
    def _parse_results(stdout: str) -> Dict[str, Any]:
        match = re.search(
            r"=== RESULTS_JSON_BEGIN ===\s*(\{.*?\})\s*=== RESULTS_JSON_END ===",
            stdout,
            re.DOTALL,
        )
        if not match:
            return {}
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            return {}

    # ------------------------------------------------------------------
    # Auto-fix heuristics
    # ------------------------------------------------------------------
    def _auto_fix(self, script_path: Path, stderr: str) -> Optional[str]:
        """Attempt a lightweight, safe auto-fix for common runtime errors.

        Returns a human-readable description of the applied fix, or None.
        """
        source = script_path.read_text(encoding="utf-8")
        new_source = source
        description: Optional[str] = None

        # XGBoost in some environments complains about the default 'use_label_encoder'
        # argument. Strip it if we see a related error.
        if "use_label_encoder" in stderr and "use_label_encoder" in new_source:
            new_source = re.sub(r",?\s*use_label_encoder\s*=\s*\w+", "", new_source)
            description = "Removed deprecated XGBoost 'use_label_encoder' argument"

        # Older sklearn lacks n_jobs on some estimators; strip if reported.
        if "unexpected keyword argument 'n_jobs'" in stderr:
            new_source = re.sub(r",?\s*n_jobs\s*=\s*-?\d+", "", new_source)
            description = "Removed unsupported 'n_jobs' argument"

        # If StandardScaler failed because of non-numeric data slipping through,
        # fall back to pandas numeric coercion in load_dataset.
        if "could not convert string to float" in stderr and "pd.to_numeric" not in new_source:
            new_source = new_source.replace(
                "X = X.fillna(X.median(numeric_only=True))",
                "X = X.apply(pd.to_numeric, errors='coerce')\n    X = X.fillna(X.median(numeric_only=True))",
            )
            description = "Coerced feature columns to numeric before scaling"

        if new_source != source:
            script_path.write_text(new_source, encoding="utf-8")
            return description
        return None

    # ------------------------------------------------------------------
    # Metric validation
    # ------------------------------------------------------------------
    def _validate_metrics(
        self, summary: Dict[str, Any]
    ) -> tuple[List[str], Dict[str, Dict[str, float]]]:
        recommendations: List[str] = []
        metrics: Dict[str, Dict[str, float]] = summary.get("results", {})

        for algo in self.required_algorithms:
            if algo == "xgboost" and not summary.get("xgboost_available", True):
                recommendations.append(
                    "XGBoost is not installed in this environment; install 'xgboost' to enable the 5th algorithm."
                )
                continue
            result = metrics.get(algo)
            if result is None:
                recommendations.append(f"Algorithm '{algo}' did not produce any result")
                continue
            if "error" in result:
                recommendations.append(
                    f"Algorithm '{algo}' raised an error: {result['error']}"
                )
                continue
            accuracy = float(result.get("accuracy", 0.0))
            if accuracy < self.min_accuracy:
                recommendations.append(
                    f"Algorithm '{algo}' scored accuracy={accuracy:.3f} below threshold"
                    f" {self.min_accuracy:.2f}; consider hyperparameter tuning or feature engineering."
                )
        return recommendations, metrics

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------
    def review(self, script_path: str | Path, work_dir: str | Path) -> ReviewReport:
        script_path = Path(script_path)
        work_dir = Path(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)

        report = ReviewReport()
        report.static_issues = self.static_check(script_path)
        if report.static_issues:
            report.recommendations.extend(
                f"[static] {issue}" for issue in report.static_issues
            )

        try:
            dataset_path = self.fetch_dataset(work_dir / "iris.csv")
            report.dataset_path = str(dataset_path)
        except Exception as exc:  # noqa: BLE001
            report.recommendations.append(f"Failed to download public dataset: {exc}")
            return report

        last_completed: Optional[subprocess.CompletedProcess] = None
        for attempt in range(self.max_retries + 1):
            completed = self._run_script(script_path, dataset_path)
            last_completed = completed
            report.stdout = completed.stdout
            report.stderr = completed.stderr
            report.exit_code = completed.returncode

            if completed.returncode == 0:
                break

            fix = self._auto_fix(script_path, completed.stderr)
            if fix is None:
                break
            report.fixes_applied.append(f"attempt {attempt + 1}: {fix}")

        if last_completed is None or last_completed.returncode != 0:
            report.recommendations.append(
                "Script failed to execute. See stderr for details."
            )
            return report

        summary = self._parse_results(report.stdout)
        if not summary:
            report.recommendations.append(
                "Could not parse RESULTS_JSON block from script stdout."
            )
            return report

        report.summary = summary
        rec, metrics = self._validate_metrics(summary)
        report.recommendations.extend(rec)
        report.metrics = metrics
        # Success means: script ran, metrics parsed, and every required
        # (available) algorithm met the accuracy threshold.
        report.success = not any(
            r.startswith("Algorithm ") or r.startswith("[static]") for r in report.recommendations
        ) and bool(metrics)
        return report
