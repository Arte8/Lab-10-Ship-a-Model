import math
import os

import gradio as gr
import pandas as pd

from bike_data import FEATURES
from stationwatch.registry import load


def predict(model, meta, *values):
    try:
        if len(values) != 8 or any(v is None for v in values):
            raise ValueError("All eight inputs are required")
        x = [float(v) for v in values]
        if not all(math.isfinite(v) for v in x):
            raise ValueError("Inputs must be finite")
        h, d, t, r, c, b, e, m = x
        if not (
            5 <= h <= 22
            and 0 <= d <= 6
            and -50 <= t <= 60
            and r >= 0
            and c in (15, 19, 23, 27, 35)
            and 0 <= b <= c
            and e in (0, 1)
            and 0 <= m <= 719
        ):
            raise ValueError("Input out of range; check station values")
        if not all(v.is_integer() for v in (h, d, c, b, e, m)):
            raise ValueError("Discrete inputs must be whole numbers")
        p = float(model.predict_proba(pd.DataFrame([x], columns=FEATURES))[0, 1])
        warning = p >= meta["settings"]["warning_threshold"]
        return p, "Warning" if warning else "No warning"
    except (ValueError, TypeError) as exc:
        return None, str(exc)


def build_app(model, meta):
    with gr.Blocks() as app:
        gr.Markdown("# Stationwatch")
        inputs = [gr.Number(label=name) for name in FEATURES]
        button = gr.Button("Predict")
        probability = gr.Number(label="Probability")
        message = gr.Textbox(label="Status")
        button.click(
            lambda *x: predict(model, meta, *x),
            inputs,
            [probability, message],
            api_name="predict",
        )
    return app


def main():
    root = os.getenv("MODEL_ROOT", "registry")
    version = os.getenv("MODEL_VERSION", "v0002")
    try:
        model, meta = load(root, version)
    except (ValueError, OSError) as exc:
        print(f"Startup failed: {exc}", flush=True)
        return 1
    print(f"Stationwatch serving {meta['version']}", flush=True)
    build_app(model, meta).launch()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
