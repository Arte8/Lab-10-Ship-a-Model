# Operations hand-over

StationWatch estimates the probability that a bike-share station will run empty
in the following hour. The selected model is random forest (100 trees, depth 12). We ship v0002. Set
MODEL_ROOT=registry and MODEL_VERSION=v0002 and start the service from the
repository root with `python -m stationwatch.serve`.

We selected positive-class F1 because both missed shortages and unnecessary van
journeys matter. The majority baseline achieved validation accuracy
0.7483 but F1 0.0000. Six configurations were compared
on identical validation rows. The winner achieved F1 0.6584.
Candidates within the observed seed range width were: logistic C=1.0, forest depth=6, forest depth=12. This is a
heuristic, not a significance test. We retained the highest original validation
F1, breaking exact ties by sweep order.

Across three seeds the chosen settings achieved mean validation F1
0.6538, ranging from 0.6461 to 0.6584. The sensitivity
runs resplit only the development rows, leaving the original test set isolated.
The chosen model was scored once on the test rows: accuracy 0.8467,
precision 0.7398, recall 0.6026, F1 0.6642
and ROC-AUC 0.9001. At threshold 0.5 it missed
120 empty station-hours and raised 64 false alarms. Accuracy
alone conceals these operational failures.

Run `python -m stationwatch.cli --finalize` to reproduce the numerical reports.
The CSV and registry metadata record settings, Git revision and training
fingerprint; metadata also records library versions and the model hash. The two
release snapshots share the same selected model and final evaluation.

The data are synthetic. We have not tested real stations, extreme events,
forecast errors, probability calibration or actual dispatch costs. Use the
warnings as decision support rather than automatic dispatch instructions.
Validate on real operational records before deployment.
