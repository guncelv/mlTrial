# mlTrial — Two-Agent ML System

A minimal two-agent workflow that pairs a **Builder** agent, which
writes a machine-learning pipeline, with a **Reviewer** agent, which
statically checks the generated code, runs it against a publicly
accessible dataset, and validates the results.

## Agents

### 1. Builder agent (`agents/builder_agent.py`)

Generates a self-contained Python ML pipeline script that trains and
evaluates five prominent classifiers on a tabular classification
dataset:

1. Logistic Regression
2. Support Vector Machine (SVM)
3. K-Nearest Neighbors (KNN)
4. Random Forest
5. XGBoost

The generated script is CLI driven — it accepts any CSV dataset and
target column, performs stratified train/test split, standard
scaling, and prints a JSON report of per-model accuracy, macro-F1 and
training time between `=== RESULTS_JSON_BEGIN ===` /
`=== RESULTS_JSON_END ===` markers so that downstream tooling can
parse it reliably.

### 2. Reviewer agent (`agents/reviewer_agent.py`)

Performs end-to-end validation:

- **Static checks** — parses the generated file with `ast`, verifies
  that all five algorithms and required imports are present, and that
  the results marker is emitted.
- **Public dataset download** — fetches the
  [UCI Iris dataset](https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data)
  and normalises it into a proper CSV with a header row.
- **Execution** — runs the generated script as a subprocess against
  the downloaded CSV.
- **Auto-fix loop** — when the script fails, the reviewer applies a
  small set of safe heuristic fixes (e.g. stripping deprecated
  XGBoost arguments, coercing non-numeric features) and retries.
- **Metric validation** — parses the JSON report and flags any model
  that fell below the configured accuracy threshold, missing models,
  or errors, emitting human-readable recommendations.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python main.py --verbose
```

Optional flags:

- `--out-dir build` — where to place the generated script and dataset.
- `--min-accuracy 0.8` — minimum per-model accuracy the reviewer will
  accept.
- `--dataset-url <url>` — use a different public CSV dataset (must
  match `--target` and the reviewer's `dataset_columns`).
- `--target species` — target column name for the dataset.

The orchestrator prints the review report and exits non-zero if the
reviewer found any blocking issues.

## Project layout

```
agents/
  __init__.py
  builder_agent.py      # Generates ml_pipeline.py
  reviewer_agent.py     # Reviews, runs, validates
main.py                 # Orchestrator
requirements.txt
```
