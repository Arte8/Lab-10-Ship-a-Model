import pytest

from stationwatch.config import Config, load_config
from stationwatch.data import fingerprint, split_data
from stationwatch.tracking import best_run, log_run
from stationwatch.train import fit_model, metrics


@pytest.mark.parametrize(
    "env,override,expected", [(None, {}, 7), ("8", {}, 8), ("8", {"seed": 9}, 9)]
)
def test_precedence(tmp_path, monkeypatch, env, override, expected):
    p = tmp_path / "config.yaml"
    p.write_text("seed: 7")
    monkeypatch.delenv("STATIONWATCH_SEED", raising=False)
    if env:
        monkeypatch.setenv("STATIONWATCH_SEED", env)
    assert load_config(p, override).seed == expected


def test_invalid():
    with pytest.raises(ValueError, match="Invalid warning_threshold"):
        Config(warning_threshold=2)
    with pytest.raises(ValueError, match="Unknown setting"):
        load_config(overrides={"sead": 1})


def test_split():
    a, b, c = split_data(42)
    assert [len(a), len(b), len(c)] == [3600, 1200, 1200]
    assert not set(a.index) & set(b.index)
    assert not set(a.index) & set(c.index)
    assert not set(b.index) & set(c.index)


def test_repeat(fitted):
    a, b, _ = split_data(42)
    assert fingerprint(a) == fitted[1]["fingerprint"]
    assert fingerprint(split_data(43)[0]) != fingerprint(a)
    assert (
        metrics(
            fit_model(
                Config(
                    model_type="forest", forest_n_estimators=100, forest_max_depth=12
                ),
                a,
            ),
            b,
        )
        == fitted[1]["validation"]
    )


def test_baseline(fitted):
    assert fitted[1]["validation"]["f1"] > fitted[1]["baseline"]["f1"]


def test_log(tmp_path):
    for f in (0.2, 0.7):
        log_run(tmp_path, {"validation": {"f1": f}})
    assert best_run(tmp_path)["validation"]["f1"] == 0.7
