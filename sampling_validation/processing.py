"""File-based MF4 decoding and calls to the unchanged production sampler."""
from __future__ import annotations

import inspect
import json
import resource
import sys
import time
from collections import Counter
from pathlib import Path

from asammdf import MDF, Signal

from .constants import METHOD_DEFINITIONS, MDF_VERSION

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sampling"))
from ca_signal_resample import resample_mdf  # noqa: E402


def _notify(progress, value, message):
    if progress is not None:
        progress(float(value), message)


def _decode_can_log(path, dbc_path, progress=None):
    """Decode BLF/ASC frames with python-can and the selected DBC into an MDF."""
    import can
    import cantools

    database = cantools.database.load_file(str(dbc_path))
    frames = {}
    skipped = 0
    first_timestamp = None
    reader = can.LogReader(str(path))
    try:
        for index, frame in enumerate(reader):
            if first_timestamp is None:
                first_timestamp = float(frame.timestamp)
            try:
                decoded = database.decode_message(
                    frame.arbitration_id, bytes(frame.data), decode_choices=False,
                    allow_truncated=False,
                )
            except (KeyError, ValueError, cantools.database.errors.DecodeError):
                skipped += 1
                continue
            timestamp = float(frame.timestamp) - first_timestamp
            message_id = int(frame.arbitration_id)
            for name, value in decoded.items():
                message = database.get_message_by_frame_id(message_id)
                key = (message_id, name)
                samples, times, unit = frames.setdefault(key, ([], [], ""))
                samples.append(value)
                times.append(timestamp)
                signal = next((item for item in message.signals if item.name == name), None)
                if signal is not None:
                    frames[key] = (samples, times, signal.unit or "")
            if progress and index and index % 100000 == 0:
                _notify(progress, 0.1 + 0.25 * min(1.0, index / max(index + 1, 1000000)), f"Reading CAN log ({index:,} frames)")
    finally:
        reader.stop()

    if not frames:
        raise ValueError("The selected DBC did not decode any signals from this BLF/ASC log.")

    decoded_mdf = MDF(version=MDF_VERSION)
    signals = []
    for (message_id, name), (samples, times, unit) in frames.items():
        # Include CAN ID so same-named DBC signals in different messages remain distinct.
        channel_name = f"{name}__CAN_{message_id:X}"
        signals.append(Signal(
            samples=samples,
            timestamps=times,
            name=channel_name,
            unit=unit,
            comment=f"Decoded from {Path(path).suffix.upper()} using DBC {Path(dbc_path).name}; CAN ID 0x{message_id:X}.",
        ))
    decoded_mdf.append(signals, common_timebase=False)
    decoded_mdf._sampling_skipped_frames = skipped
    return decoded_mdf


def _channel_descriptors(mdf):
    """Read channel identifiers without retaining sample arrays."""
    descriptors = []
    occurrences = Counter()
    for channel in mdf.iter_channels(raw=True):
        name = str(channel.name)
        if getattr(channel, "samples", None) is None or getattr(channel, "timestamps", None) is None:
            continue
        if len(channel.samples) != len(channel.timestamps):
            continue
        if getattr(channel.samples, "ndim", 1) != 1:
            continue
        occurrence = occurrences[name]
        occurrences[name] += 1
        descriptors.append({
            "id": f"{name}\x1f{occurrence}",
            "name": name,
            "occurrence": occurrence,
            "group": int(channel.group_index),
            "index": int(channel.channel_index),
            "unit": str(getattr(channel, "unit", "") or ""),
        })
        del channel
    counts = Counter(item["name"] for item in descriptors)
    for item in descriptors:
        item["label"] = item["name"] if counts[item["name"]] == 1 else f"{item['name']} (occurrence {item['occurrence'] + 1})"
    return descriptors


def process_files(mf4_path, dbc_path, output_dir, progress=None):
    """Decode once, save raw decode, then save 1s and 0.5s sampler results."""
    mf4_path = Path(mf4_path)
    dbc_path = Path(dbc_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    methods = {}
    errors = []

    _notify(progress, 0.03, f"Opening {mf4_path.suffix[1:].upper()} input")
    decode_start = time.perf_counter()
    if mf4_path.suffix.lower() in (".blf", ".asc"):
        _notify(progress, 0.1, "Decoding CAN frames with the selected DBC")
        decoded = _decode_can_log(mf4_path, dbc_path, progress)
    else:
        with MDF(str(mf4_path)) as message_mdf:
            kwargs = {"ignore_value2text_conversion": True}
            try:
                if "ignore_invalid_signals" in inspect.signature(MDF.extract_bus_logging).parameters:
                    kwargs["ignore_invalid_signals"] = True
            except (TypeError, ValueError):
                pass
            _notify(progress, 0.1, "Decoding CAN signals with the matching DBC")

            def decode_progress(current, total):
                fraction = min(1.0, current / total) if total else 1.0
                _notify(progress, 0.1 + 0.27 * fraction, f"Decoding CAN groups ({current}/{total})")

            decoded = message_mdf.extract_bus_logging(
                database_files={"CAN": [(str(dbc_path), 0)]},
                version=MDF_VERSION,
                progress=decode_progress,
                **kwargs,
            )
    decode_seconds = time.perf_counter() - decode_start

    if not decoded or not decoded.channels_db:
        decoded.close()
        raise ValueError("The DBC did not decode any signals from this MF4 on CAN bus 0.")

    try:
        if getattr(decoded, "_sampling_skipped_frames", 0):
            errors.append(f"CAN log decoder skipped {decoded._sampling_skipped_frames:,} frames that did not match or decode with the selected DBC.")
        _notify(progress, 0.38, "Saving unsampled decoded output")
        no_sampling_path = output_dir / "no_sampling.mf4"
        decoded.save(str(no_sampling_path), compression=2, overwrite=True)
        methods["no_sampling"] = _method_metadata(decoded, no_sampling_path, decode_seconds=decode_seconds)

        for fraction, key, label, interval in ((0.52, "sampling_1_sec", "1-second sampling", 1.0), (0.73, "sampling_0_5_sec", "0.5-second sampling", 0.5)):
            _notify(progress, fraction, f"Running original sampler at {interval:g} second(s)")
            method_start = time.perf_counter()
            sampled = resample_mdf(decoded, interval, MDF_VERSION)
            try:
                path = output_dir / f"{key}.mf4"
                sampled.save(str(path), compression=2, overwrite=True)
                methods[key] = _method_metadata(
                    sampled,
                    path,
                    processing_seconds=time.perf_counter() - method_start,
                    interval_seconds=interval,
                )
                if sampled is decoded:
                    errors.append(f"{label}: sampler returned the original MDF (no timestamped channels to reduce).")
            finally:
                if sampled is not decoded:
                    sampled.close()
    finally:
        decoded.close()

    base_names = Counter(item["name"] for item in methods["no_sampling"]["signals"])
    for key, _, label, _ in METHOD_DEFINITIONS[1:]:
        sampled_names = Counter(item["name"] for item in methods[key]["signals"])
        missing = list((base_names - sampled_names).elements())
        if missing:
            errors.append(f"{label}: channels absent from output: {', '.join(missing)}")

    result = {
        "methods": methods,
        "processing_seconds": time.perf_counter() - started,
        "peak_memory_platform_units": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "errors": errors,
        "mf4_name": mf4_path.name,
        "dbc_name": dbc_path.name,
        "mf4_size": mf4_path.stat().st_size,
        "dbc_size": dbc_path.stat().st_size,
        "mf4_version": MDF_VERSION,
        "input_info": {
            "mf4_name": mf4_path.name,
            "dbc_name": dbc_path.name,
            "mf4_size": mf4_path.stat().st_size,
            "dbc_size": dbc_path.stat().st_size,
        },
    }
    (output_dir / "run_manifest.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    result["run_dir"] = str(output_dir)
    return result


def _method_metadata(mdf, path, **metrics):
    signals = _channel_descriptors(mdf)
    return {
        "path": str(path),
        "size": Path(path).stat().st_size,
        "channel_count": len(signals),
        "signals": signals,
        **metrics,
    }
