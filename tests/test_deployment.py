import pytest

from stationwatch.registry import load, save
from stationwatch.serve import predict


def test_versions(tmp_path, fitted):
    assert save(tmp_path, *fitted) == "v0001"
    before = (tmp_path / "v0001" / "model.joblib").read_bytes()
    assert save(tmp_path, *fitted) == "v0002"
    assert (tmp_path / "v0001" / "model.joblib").read_bytes() == before
    assert load(tmp_path, "v0001")[1]["version"] == "v0001"
    assert load(tmp_path)[1]["version"] == "v0002"


def test_damage(tmp_path, fitted):
    save(tmp_path, *fitted)
    p = tmp_path / "v0001" / "model.joblib"
    p.write_bytes(p.read_bytes() + b"damage")
    with pytest.raises(ValueError, match="hash mismatch"):
        load(tmp_path)


def test_card(tmp_path, fitted):
    save(tmp_path, *fitted)
    card = (tmp_path / "v0001" / "MODEL_CARD.md").read_text()
    for heading in ("Intended use", "Model", "Data", "Results", "Limits"):
        assert f"## {heading}" in card
    assert "Baseline" in card


def test_prediction(fitted):
    x = [8, 1, 15, 0, 19, 3, 0, 120]
    p, _ = predict(*fitted, *x)
    assert 0 <= p <= 1
    assert "range" in predict(*fitted, 99, *x[1:])[1]
    assert "required" in predict(*fitted, None, *x[1:])[1]
