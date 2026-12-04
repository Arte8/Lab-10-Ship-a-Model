import pytest

from stationwatch.config import Config
from stationwatch.data import fingerprint, split_data
from stationwatch.train import fit_model, metrics


@pytest.fixture(scope="module")
def fitted():
    a, b, _ = split_data(42)
    model = fit_model(
        Config(model_type="forest", forest_n_estimators=100, forest_max_depth=12), a
    )
    score = metrics(model, b)
    base = metrics(
        fit_model(
            Config(model_type="forest", forest_n_estimators=100, forest_max_depth=12),
            a,
            True,
        ),
        b,
    )
    return model, dict(
        settings={"warning_threshold": 0.5},
        fingerprint=fingerprint(a),
        validation=score,
        baseline=base,
        test=score,
    )
