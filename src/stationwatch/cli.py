import argparse
import importlib.metadata
import json
from dataclasses import asdict, replace
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

from bike_data import TARGET
from stationwatch.config import load_config
from stationwatch.data import fingerprint, split_data
from stationwatch.tracking import code_version, log_run
from stationwatch.train import fit_model, metrics


def sweep(config, finalize=False, publish=False):
    train, val, test = split_data(config.seed)
    records = []

    def run(cfg, tr, va, phase, baseline=False):
        model = fit_model(cfg, tr, baseline)
        record = dict(
            phase=phase,
            settings=asdict(cfg),
            fingerprint=fingerprint(tr),
            code_version=code_version(),
            validation=metrics(model, va, cfg.warning_threshold),
        )
        log_run(cfg.runs_dir, record)
        records.append(record)
        return model, record

    _, base = run(config, train, val, "baseline", True)
    candidates = [
        replace(config, model_type="logistic", logistic_c=c) for c in (0.01, 0.1, 1.0)
    ]
    candidates += [
        replace(config, model_type="forest", forest_max_depth=d) for d in (3, 6, 12)
    ]
    fitted = [run(c, train, val, "sweep") for c in candidates]
    model, winner = max(fitted, key=lambda pair: pair[1]["validation"]["f1"])
    chosen = replace(config, **winner["settings"])
    scores = [winner["validation"]["f1"]]
    # Keep the original held-out test rows isolated in sensitivity runs.
    development = pd.concat([train, val])
    for seed in [s for s in (42, 123, 2026, 2027) if s != config.seed][:2]:
        tr, va = train_test_split(
            development, test_size=0.25, stratify=development[TARGET], random_state=seed
        )
        _, rec = run(replace(chosen, seed=seed), tr, va, "sensitivity")
        scores.append(rec["validation"]["f1"])
    spread = max(scores) - min(scores)
    tied = [
        r["settings"]
        for _, r in fitted
        if winner["validation"]["f1"] - r["validation"]["f1"] <= spread
    ]
    final = dict(
        winner,
        baseline=base["validation"],
        seed_mean=sum(scores) / len(scores),
        seed_range=[min(scores), max(scores)],
        effectively_tied=tied,
        libraries={
            p: importlib.metadata.version(p)
            for p in ("numpy", "pandas", "scikit-learn", "joblib", "PyYAML", "gradio")
        },
    )
    Path("reports").mkdir(exist_ok=True)
    pd.json_normalize(records).to_csv("reports/results.csv", index=False)
    if not finalize:
        print(json.dumps(final, indent=2))
        return final
    final["test"] = metrics(model, test, chosen.warning_threshold)
    if publish:
        from stationwatch.registry import save

        # Two immutable snapshots of the same selected model, not two test evaluations.
        save(config.versions_dir, model, final)
        save(config.versions_dir, model, final)
    Path("reports").mkdir(exist_ok=True)
    pd.json_normalize(records).to_csv("reports/results.csv", index=False)
    Path("reports/final.json").write_text(json.dumps(final, indent=2))
    print(json.dumps(final, indent=2))
    return final


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config")
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--finalize", action="store_true")
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    try:
        overrides = dict(
            (k, yaml.safe_load(v)) for k, v in (s.split("=", 1) for s in args.set)
        )
        sweep(
            load_config(args.config, overrides),
            args.finalize or args.publish,
            args.publish,
        )
    except (ValueError, OSError, yaml.YAMLError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
