"""Keep last-step train and validation metrics independent in regional storage."""

import json
import math
import tempfile


def split_eval_upload(native, prepare, upload):
    def write(logger, metrics, step, kind):
        if kind == "train":
            return native(logger, metrics, step, kind)
        if kind == "running_eval":
            return
        if kind != "eval":
            raise ValueError(f"Unknown MaxText metric type: {kind}")
        row = prepare(metrics, step, logger.config.run_name)
        dest = logger.config.metrics_dir.rstrip("/") + f"/eval_step_{int(step):06d}.txt"
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8") as f:
            f.write(json.dumps(row, allow_nan=False) + "\n")
            f.flush()
            upload(dest, f.name)

    return write


def extract(rows, row, run):
    if row["run_name"] != run:
        raise ValueError("Run-name mismatch in metrics")
    step = int(row["step"])
    for k, v in row.items():
        if (
            k in ("step", "run_name")
            or isinstance(v, bool)
            or not isinstance(v, (int, float))
        ):
            continue
        if not math.isfinite(v):
            raise ValueError("Nonfinite production metric: " + k)
        mode = int(k.startswith(("eval/", "evaluation/")))
        rows.setdefault((step, mode), {})[k] = v
