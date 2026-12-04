# Stationwatch v0001

## Intended use
Estimate the chance a station runs empty in the next hour to support van dispatch.
Not an automatic dispatch decision.

## Model
{'seed': 42, 'model_type': 'forest', 'logistic_c': 1.0, 'forest_n_estimators': 100, 'forest_max_depth': 12, 'warning_threshold': 0.5, 'runs_dir': 'runs', 'versions_dir': 'registry'}

## Data
6,000 synthetic station-hours; stratified 60/20/20 split.
Training fingerprint: 556070d848212e2da87976755ae989b18e4d6225089e7308218867871cb8434c.

## Results
Baseline validation F1: 0.0000.
Model validation F1: 0.6584.
The test rows were scored once for the chosen model.
Test F1: 0.6642; missed empty stations: 120;
false alarms: 64.

## Limits
No real station records, future weather forecasts, station identities or actual
van dispatch outcomes were tested. Probabilities are not verified as calibrated.
