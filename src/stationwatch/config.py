import os
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Config:
    seed: int = 42
    model_type: str = "logistic"
    logistic_c: float = 1.0
    forest_n_estimators: int = 100
    forest_max_depth: int = 6
    warning_threshold: float = 0.5
    runs_dir: str = "runs"
    versions_dir: str = "registry"

    def __post_init__(self):
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("Invalid seed")
        if self.model_type not in {"logistic", "forest"}:
            raise ValueError("Invalid model_type")
        if type(self.logistic_c) not in (int, float) or not 0 < self.logistic_c < float(
            "inf"
        ):
            raise ValueError("Invalid logistic_c")
        if type(self.forest_max_depth) is not int or self.forest_max_depth < 1:
            raise ValueError("Invalid forest_max_depth")
        if (
            type(self.warning_threshold) not in (int, float)
            or not 0 < self.warning_threshold < 1
        ):
            raise ValueError("Invalid warning_threshold")
        if type(self.forest_n_estimators) is not int or self.forest_n_estimators < 1:
            raise ValueError("Invalid forest_n_estimators")
        for key in ("runs_dir", "versions_dir"):
            if (
                not isinstance(getattr(self, key), str)
                or not getattr(self, key).strip()
            ):
                raise ValueError(f"Invalid {key}")


def load_config(path=None, overrides=None):
    values = asdict(Config())
    layers = []
    if path:
        loaded = yaml.safe_load(Path(path).read_text())
        layers.append({} if loaded is None else loaded)
    layers.append(
        {
            k.removeprefix("STATIONWATCH_").lower(): yaml.safe_load(v)
            for k, v in os.environ.items()
            if k.startswith("STATIONWATCH_")
        }
    )
    layers.append(overrides or {})
    for layer in layers:
        if not isinstance(layer, dict):
            raise ValueError("Configuration must be a mapping")
        for key, value in layer.items():
            if key not in values:
                raise ValueError(f"Unknown setting: {key}")
            values[key] = value
    return Config(**values)
