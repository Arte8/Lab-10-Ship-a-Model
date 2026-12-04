
# stationwatch: will this station run out of bikes?

Model card: [Version v0002](registry/v0002/MODEL_CARD.md)

Run:

```cmd
set MODEL_ROOT=registry
set MODEL_VERSION=v0002
python -m stationwatch.serve
```

## What it does



## What it does

Stationwatch is a machine learning application that predicts whether a
bike-sharing station will run out of bikes. It uses eight station and
environmental features to estimate the probability of an empty station
and produces a warning when the predicted probability reaches the
configured threshold.

The project demonstrates reproducible machine learning, experiment
tracking, model versioning, automated testing and local deployment
through Gradio.

## How to run it

### Create and activate the Python 3.12 environment

```cmd
git clone https://github.com/Arte8/Lab-10-Ship-a-Model
cd Lab-10-Ship-a-Model
conda env create -f environment.yml
conda activate lab10-ship-a-model
```

### Install dependencies

If not already installed by the environment configuration:

```cmd
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
python -m pip install -e .
```

### Run the experiment sweep

```cmd
python -m stationwatch.cli
```

### Reproduce the final evaluation reports

```cmd
python -m stationwatch.cli --finalize
```

### Launch the published application

```cmd
set MODEL_ROOT=registry
set MODEL_VERSION=v0002
python -m stationwatch.serve
```

### Run automated tests

```cmd
python -m pytest
```

## Configuration

Stationwatch uses a validated configuration with the following
precedence, from lowest to highest priority:

1. Default configuration values.
2. YAML configuration files.
3. STATIONWATCH-prefixed environment variables.
4. Command-line overrides.

Configuration examples are provided in the `configs/` directory
and `.env.example`.

Local `.env` files are excluded from Git.

The configuration controls the random seed, model type,
hyperparameters, warning threshold and artifact directories.

## Data and split

The supplied `bike_data.py` generator produces 6,000 synthetic
station observations.

The eight input features are:

- `hour`
- `weekday`
- `temp_c`
- `rain_mm`
- `capacity`
- `bikes_now`
- `event_nearby`
- `minutes_since_restock`

The target variable is `runs_empty`.

The dataset is divided into stratified training, validation and
test partitions using a 60/20/20 split.

| Partition | Percentage | Observations |
|---|---:|---:|
| Training | 60% | 3,600 |
| Validation | 20% | 1,200 |
| Test | 20% | 1,200 |
| Total | 100% | 6,000 |

The primary random seed is 42. Model selection uses validation
results, while the held-out test set is reserved for final
evaluation.

A SHA-256 training-data fingerprint supports reproducibility.

## Experiments

A majority-class baseline was compared with six candidate
configurations:

- Logistic Regression with C values of 0.01, 0.1 and 1.0.
- Random Forest with maximum depths of 3, 6 and 12.

The selected model was a Random Forest with the following settings:

| Hyperparameter | Value |
|---|---:|
| Random seed | 42 |
| Number of estimators | 100 |
| Maximum depth | 12 |
| Warning threshold | 0.5 |

Model selection was based on validation F1-score.

Sensitivity analysis used seeds 42, 123 and 2026.

### Model performance

| Metric | Baseline (Validation) | Validation | Test |
|---|---:|---:|---:|
| Accuracy | 0.7483 | 0.8400 | 0.8467 |
| Precision | 0.0000 | 0.7115 | 0.7398 |
| Recall | 0.0000 | 0.6126 | 0.6026 |
| F1-score | 0.0000 | 0.6584 | 0.6642 |
| ROC-AUC | 0.5000 | 0.8862 | 0.9001 |

### Seed sensitivity

| Statistic | Validation F1 |
|---|---:|
| Mean | 0.6538 |
| Minimum | 0.6461 |
| Maximum | 0.6584 |

Logistic Regression with C = 1.0 and Random Forest with maximum
depth 6 were effectively tied with the selected model within
the observed seed variation.

The majority-class baseline achieved relatively high accuracy
but failed to identify stations that run empty, demonstrating
why accuracy alone is insufficient for imbalanced classification.

Experiment logs are generated locally in:

- `runs/runs.jsonl`

Numerical reports are stored in:

- `reports/results.csv`
- `reports/final.json`

The `runs/` directory is excluded from Git, while the numerical
reports remain committed to the repository.

## Versions

The model registry contains two immutable published snapshots
of the selected model.

| Version | Description |
|---|---|
| v0001 | Initial registered model snapshot |
| v0002 | Second registered snapshot and shipped application version |

Each version includes:

- A serialized model artifact.
- Model metadata.
- A model integrity hash.
- A model card.

Published versions must not be overwritten.

The shipped application uses version `v0002`.

### Security warning

Joblib and pickle-based model files can execute arbitrary code
during deserialization.

Only load trusted model artifacts.

Hash verification detects changes relative to the recorded hash
but does not independently establish that an artifact is
trustworthy.

## Running the app

Set the model registry location and requested version:

```cmd
set MODEL_ROOT=registry
set MODEL_VERSION=v0002
python -m stationwatch.serve
```

Open the following URL in a browser:

http://127.0.0.1:7860

### Environment variables

| Variable | Value | Purpose |
|---|---|---|
| MODEL_ROOT | registry | Model registry location |
| MODEL_VERSION | v0002 | Published model version |

The application accepts eight input features and returns a
probability and warning status.

Invalid station values are rejected, and unavailable model
versions produce a clear startup error.

### Example prediction

| Input | Value |
|---|---:|
| Hour | 8 |
| Weekday | 1 |
| Temperature | 15 |
| Rain | 0 |
| Capacity | 19 |
| Bikes available | 3 |
| Event nearby | 0 |
| Minutes since restock | 120 |

Prediction result:

- Probability: 0.6979101338820839
- Status: Warning

### Invalid input

An invalid hour of 99 produces:

```text
Input out of range; check station values
```

### Missing model version

Requesting version `v9999` produces:

```text
Startup failed: Version v9999 not found.
Available: ['v0001', 'v0002']
```

Manual verification evidence is recorded in:

`reports/app_check.txt`

## Tests

The project uses pytest for automated testing and Ruff for
formatting and linting.

### Check formatting

```cmd
python -m ruff format --check .
```

### Check code quality

```cmd
python -m ruff check .
```

### Run automated tests

```cmd
python -m pytest
```

### Check dependency compatibility

```cmd
python -m pip check
```

The automated test suite contains 12 passing test cases in
the development environment.

Manual application verification covers:

- Application startup.
- Valid prediction.
- Invalid input.
- Missing model version.

## Limitations

The dataset is synthetic and may not represent real-world
bike-sharing demand.

The selected model achieves a test recall of 0.6026, meaning
some stations that run empty are not detected.

The test confusion matrix contains:

| Classification | Count |
|---|---:|
| True negatives | 834 |
| False positives | 64 |
| False negatives | 120 |
| True positives | 182 |

The warning threshold of 0.5 has not been optimized against
real operational costs.

Several candidate configurations performed similarly within
the observed seed variation. Therefore, the selected Random
Forest cannot be considered conclusively superior.

The application is a local demonstration and has not been
validated for production deployment.
