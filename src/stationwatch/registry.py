import hashlib
import json
from pathlib import Path

import joblib

from stationwatch.card import model_card


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def versions(root):
    return sorted(
        p.name for p in Path(root).glob("v[0-9][0-9][0-9][0-9]") if p.is_dir()
    )


def save(root, model, metadata):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    number = max((int(v[1:]) for v in versions(root)), default=0) + 1
    while True:
        folder = root / f"v{number:04d}"
        try:
            folder.mkdir()
            break
        except FileExistsError:
            number += 1
    path = folder / "model.joblib"
    joblib.dump(model, path)
    meta = dict(metadata, version=folder.name, model_hash=digest(path))
    (folder / "metadata.json").write_text(json.dumps(meta, indent=2))
    (folder / "MODEL_CARD.md").write_text(model_card(meta))
    return folder.name


def load(root, version="latest"):
    available = versions(root)
    if version == "latest" and available:
        version = available[-1]
    if version not in available:
        raise ValueError(f"Version {version} not found. Available: {available}")
    folder = Path(root) / version
    meta = json.loads((folder / "metadata.json").read_text())
    path = folder / "model.joblib"
    if digest(path) != meta["model_hash"]:
        raise ValueError("Model hash mismatch; refusing to load")
    return joblib.load(path), meta
