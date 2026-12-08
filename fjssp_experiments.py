"""Record GA–TS runs and summarize seed variation within one configuration."""

from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import re

import pandas as pd

MAX_SEED = 2**31 - 1


def parse_seeds(text: str) -> list[int]:
    """Read distinct nonnegative integer seeds."""
    chunks = [chunk for chunk in re.split(r"[,;\s]+", text.strip()) if chunk]
    if not chunks:
        raise ValueError("Hãy nhập ít nhất một seed.")
    seeds = []
    for chunk in chunks:
        if not re.fullmatch(r"[0-9]{1,10}", chunk) or int(chunk) > MAX_SEED:
            raise ValueError(f"Seed phải là số nguyên từ 0 đến {MAX_SEED}.")
        seeds.append(int(chunk))
    if len(set(seeds)) != len(seeds):
        raise ValueError("Danh sách seed có giá trị trùng. Mỗi seed chỉ nhập một lần.")
    return seeds


def record_run(run_id, result, params, context):
    quantities = json.dumps(context["quantities"], sort_keys=True)
    group_data = json.dumps([context["source_digest"], quantities, params], sort_keys=True)
    return {
        "run_id": run_id,
        "group_id": sha256(group_data.encode("utf-8")).hexdigest(),
        "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": result.seed,
        "z_best": result.evaluation.z,
        "runtime_s": result.elapsed,
        "generations": result.generations,
        "stop_reason": result.reason,
        "input_source": context["source_name"],
        "input_digest": context["source_digest"],
        "order_quantities": quantities,
        **params,
    }


def summarize_runs(records: pd.DataFrame) -> dict:
    """Count every run and use each seed once to describe spread."""
    z = records.drop_duplicates(subset="seed")["z_best"]
    return {
        "runs": len(records),
        "seeds": len(z),
        "z_min": z.min(),
        "z_mean": z.mean(),
        "z_max": z.max(),
        "z_std": z.std(ddof=1),
    }


def export_history(history: list[dict]) -> bytes:
    """Export metadata and full results joined by run_id."""
    records = pd.DataFrame([run["record"] for run in history])
    summary = pd.DataFrame([
        {"group_id": group_id, "input_source": group["input_source"].iloc[0], **summarize_runs(group)}
        for group_id, group in records.groupby("group_id", sort=False)
    ])
    sheets = {"Runs": records, "Summary": summary}
    details = {"Schedule": [], "Jobs": [], "Convergence": []}
    for run in history:
        result = run["result"]
        for name, frame in (
            ("Schedule", result.evaluation.schedule),
            ("Jobs", result.evaluation.jobs),
            ("Convergence", result.history),
        ):
            details[name].append(frame.assign(run_id=run["record"]["run_id"], seed=result.seed))

    for name, frames in details.items():
        combined = pd.concat(frames, ignore_index=True)
        sheets[name] = combined[["run_id", "seed", *frames[0].columns[:-2]]]

    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name, index=False)
            if "input_source" in frame:
                source_column = frame.columns.get_loc("input_source") + 1
                for (cell,) in writer.sheets[name].iter_rows(min_row=2, min_col=source_column, max_col=source_column):
                    if cell.data_type == "f":
                        cell.data_type = "s"
    return output.getvalue()
