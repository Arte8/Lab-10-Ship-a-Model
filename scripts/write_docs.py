"""Generate hand-over documents from the measured final report."""

import json
from pathlib import Path


def main():
    result = json.loads(Path("reports/final.json").read_text())
    cfg = result["settings"]
    val = result["validation"]
    base = result["baseline"]
    test = result["test"]
    low, high = result["seed_range"]
    tied = ", ".join(
        f"logistic C={c['logistic_c']}"
        if c["model_type"] == "logistic"
        else f"forest depth={c['forest_max_depth']}"
        for c in result["effectively_tied"]
    )
    model = (
        f"logistic regression (C={cfg['logistic_c']})"
        if cfg["model_type"] == "logistic"
        else f"random forest ({cfg['forest_n_estimators']} trees, "
        f"depth {cfg['forest_max_depth']})"
    )
    report = f"""# Operations hand-over

StationWatch estimates the probability that a bike-share station will run empty
in the following hour. The selected model is {model}. We ship v0002. Set
MODEL_ROOT=registry and MODEL_VERSION=v0002 and start the service from the
repository root with `python -m stationwatch.serve`.

We selected positive-class F1 because both missed shortages and unnecessary van
journeys matter. The majority baseline achieved validation accuracy
{base["accuracy"]:.4f} but F1 {base["f1"]:.4f}. Six configurations were compared
on identical validation rows. The winner achieved F1 {val["f1"]:.4f}.
Candidates within the observed seed range width were: {tied}. This is a
heuristic, not a significance test. We retained the highest original validation
F1, breaking exact ties by sweep order.

Across three seeds the chosen settings achieved mean validation F1
{result["seed_mean"]:.4f}, ranging from {low:.4f} to {high:.4f}. The sensitivity
runs resplit only the development rows, leaving the original test set isolated.
The chosen model was scored once on the test rows: accuracy {test["accuracy"]:.4f},
precision {test["precision"]:.4f}, recall {test["recall"]:.4f}, F1 {test["f1"]:.4f}
and ROC-AUC {test["roc_auc"]:.4f}. At threshold {cfg["warning_threshold"]} it missed
{test["fn"]} empty station-hours and raised {test["fp"]} false alarms. Accuracy
alone conceals these operational failures.

Run `python -m stationwatch.cli --finalize` to reproduce the numerical reports.
The CSV and registry metadata record settings, Git revision and training
fingerprint; metadata also records library versions and the model hash. The two
release snapshots share the same selected model and final evaluation.

The data are synthetic. We have not tested real stations, extreme events,
forecast errors, probability calibration or actual dispatch costs. Use the
warnings as decision support rather than automatic dispatch instructions.
Validate on real operational records before deployment.
"""
    Path("REPORT.md").write_text(report, encoding="utf-8")
    readme = f"""# StationWatch — Lab 10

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

Selected: {model}. Validation F1 {val["f1"]:.4f}; test F1 {test["f1"]:.4f};
test accuracy {test["accuracy"]:.4f}. See REPORT.md and reports/final.json.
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
"""
    Path("README.md").write_text(readme, encoding="utf-8")


if __name__ == "__main__":
    main()
