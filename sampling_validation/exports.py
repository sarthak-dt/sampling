"""CSV exports and exact timestamp alignment; no interpolation is performed."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from asammdf import MDF


def read_signal(mf4_path, descriptor):
    """Load one selected channel only; callers should release it after use."""
    with MDF(str(mf4_path)) as mdf:
        signal = mdf.get(
            descriptor["name"],
            group=int(descriptor["group"]),
            index=int(descriptor["index"]),
            raw=False,
        )
        timestamps = np.asarray(signal.timestamps, dtype=np.float64)
        values = np.asarray(signal.samples)
        unit = str(getattr(signal, "unit", "") or descriptor.get("unit", ""))
    if values.ndim != 1 or values.shape[0] != timestamps.shape[0]:
        raise ValueError(f"Signal {descriptor['name']!r} is not a one-dimensional aligned channel.")
    return timestamps, values, unit


def _csv_value(value):
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return format(value, ".17g")
    return value


def write_signal_csv(mf4_path, descriptor, output_path):
    timestamps, values, _ = read_signal(mf4_path, descriptor)
    output_path = Path(output_path)
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["timestamp", descriptor["name"]])
        writer.writerows((_csv_value(ts), _csv_value(value)) for ts, value in zip(timestamps, values))
    return output_path


def _long_csv_value(value):
    """Represent MDF values as lossless scalars or explicit JSON arrays."""
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bytes):
        try:
            return value.decode("utf-8")
        except UnicodeDecodeError:
            return "0x" + value.hex()
    if isinstance(value, (list, tuple)):
        return json.dumps(value, default=str, ensure_ascii=False)
    if isinstance(value, float):
        return format(value, ".17g")
    return value


def write_all_signals_csv(mf4_path, output_path):
    """Export every one-dimensional MDF channel as timestamped long-form rows.

    Channels can have different time bases, so rows are kept per channel rather
    than joined onto a fabricated common grid. Group/channel indices preserve
    the identity of duplicate channel names.
    """
    output_path = Path(output_path)
    with MDF(str(mf4_path)) as mdf, output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["timestamp", "channel", "unit", "group_index", "channel_index", "value"])
        for signal in mdf.iter_channels(raw=False):
            timestamps = np.asarray(signal.timestamps)
            samples = np.asarray(signal.samples)
            if samples.ndim == 0 or timestamps.ndim != 1 or samples.shape[0] != timestamps.shape[0]:
                continue
            group_index = getattr(signal, "group_index", "")
            channel_index = getattr(signal, "channel_index", "")
            unit = str(getattr(signal, "unit", "") or "")
            for timestamp, sample in zip(timestamps, samples):
                writer.writerow((
                    _csv_value(timestamp), signal.name, unit, group_index,
                    channel_index, _long_csv_value(sample),
                ))
    return output_path


def combined_signal_frame(method_signals):
    """Outer join on exact timestamps and per-timestamp occurrence number.

    Duplicate timestamps are paired in their source order. Values without an
    exact matching timestamp remain blank/NaN in the other method columns.
    No rounding, interpolation, or replacement values are introduced.
    """
    output_names = {
        "no_sampling": "no_sampling",
        "sampling_1_sec": "sampling_1_sec",
        "sampling_0_5_sec": "sampling_0_5_sec",
    }
    combined = None
    for method_key, column in output_names.items():
        source = method_signals.get(method_key)
        if source is None:
            continue
        timestamps, values = source["timestamps"], source["values"]
        frame = pd.DataFrame({"timestamp": timestamps, column: values})
        duplicate_number = frame.groupby("timestamp", sort=False, dropna=False).cumcount().to_numpy()
        alignment_keys = []
        for row_index, timestamp in enumerate(timestamps):
            if np.isfinite(timestamp):
                alignment_keys.append(("finite", float(timestamp), int(duplicate_number[row_index])))
            else:
                # Invalid times are preserved as unmatchable rows, not joined
                # together by pandas' NaN-equals-NaN merge behavior.
                alignment_keys.append(("invalid", method_key, row_index))
        frame["_alignment_key"] = alignment_keys
        if combined is None:
            combined = frame
        else:
            combined = combined.merge(
                frame,
                on="_alignment_key",
                how="outer",
                sort=False,
                suffixes=("", "_next"),
            )
            combined["timestamp"] = combined["timestamp"].combine_first(combined.pop("timestamp_next"))
    if combined is None:
        return pd.DataFrame(columns=["timestamp", "no_sampling", "sampling_1_sec", "sampling_0_5_sec"])
    for column in output_names.values():
        if column not in combined.columns:
            combined[column] = np.nan
    combined = combined[["timestamp", "no_sampling", "sampling_1_sec", "sampling_0_5_sec", "_alignment_key"]]
    return combined.drop(columns="_alignment_key").sort_values("timestamp", kind="mergesort", na_position="last").reset_index(drop=True)


def write_combined_csv(method_signals, output_path):
    output_path = Path(output_path)
    combined_signal_frame(method_signals).to_csv(output_path, index=False, float_format="%.17g")
    return output_path
