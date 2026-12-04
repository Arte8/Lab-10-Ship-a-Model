# StationWatch — Lab 10

From the repository root:

```cmd
conda env create -f environment.yml
conda activate lab10-ship-a-model
python -m stationwatch.cli
```

The last command runs validation only. To reproduce the final numerical reports
use `python -m stationwatch.cli --finalize`. Do not use test scores to change the
model. For initial publication only, use `python -m stationwatch.cli --publish`.
It creates two immutable snapshots of the same selected model and evaluates the
test set once in that execution. Existing versions are never overwritten.

Configuration: defaults, YAML, STATIONWATCH_* variables, then CLI --set key=value.
The sweep varies model type, logistic C and forest depth by design.

## Results

Selected: random forest (100 trees, depth 12). Validation F1 0.6584; test F1 0.6642;
test accuracy 0.8467. See REPORT.md and reports/final.json.
Seed sensitivity uses only the original development rows.

## Application

Ship v0002. From Anaconda Prompt:

```cmd
set MODEL_ROOT=registry
set MODEL_VERSION=v0002
python -m stationwatch.serve
```

Open the printed URL. The app serves the requested version, not automatically
latest. Never load joblib files from other people: pickle loading can execute
code. A SHA-256 check verifies integrity, not provenance.

## Checks

```cmd
python -m ruff format --check .
python -m ruff check .
python -m pytest
```

The original generator is excluded from Ruff to preserve its supplied bytes.
Run logs are ignored; reports/results.csv preserves the current sweep records.
Git revision fields can change when the same experiment is reproduced.
