import json
import subprocess
from pathlib import Path


def code_version():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def log_run(folder, record):
    path = Path(folder) / "runs.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record) + "\n")


def best_run(folder):
    rows = [
        json.loads(line)
        for line in (Path(folder) / "runs.jsonl").read_text().splitlines()
    ]
    return max(rows, key=lambda row: row["validation"]["f1"])
