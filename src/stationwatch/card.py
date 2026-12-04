def model_card(meta):
    test = meta["test"]
    return f"""# Stationwatch {meta["version"]}

## Intended use
Estimate the chance a station runs empty in the next hour to support van dispatch.
Not an automatic dispatch decision.

## Model
{meta["settings"]}

## Data
6,000 synthetic station-hours; stratified 60/20/20 split.
Training fingerprint: {meta["fingerprint"]}.

## Results
Baseline validation F1: {meta["baseline"]["f1"]:.4f}.
Model validation F1: {meta["validation"]["f1"]:.4f}.
The test rows were scored once for the chosen model.
Test F1: {test["f1"]:.4f}; missed empty stations: {test["fn"]};
false alarms: {test["fp"]}.

## Limits
No real station records, future weather forecasts, station identities or actual
van dispatch outcomes were tested. Probabilities are not verified as calibrated.
"""
