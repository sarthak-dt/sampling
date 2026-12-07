#!/usr/bin/env python3
"""Decode a CAN MF4 with a DBC and run the original conversion sampler."""
import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

from asammdf import MDF

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "sampling"))
from ca_signal_resample import resample_mdf  # noqa: E402


def decode_message_mf4(mf4_path, dbc_path, version):
    """Use production's MDF.extract_bus_logging DBC decoding route."""
    with MDF(str(mf4_path)) as message_mdf:
        kwargs = {"ignore_value2text_conversion": True}
        try:
            import inspect
            if "ignore_invalid_signals" in inspect.signature(MDF.extract_bus_logging).parameters:
                kwargs["ignore_invalid_signals"] = True
        except (TypeError, ValueError):
            pass
        return message_mdf.extract_bus_logging(
            database_files={"CAN": [(str(dbc_path), 0)]},
            version=version,
            **kwargs,
        )


def run_one(input_mf4, dbc, interval, output, version):
    started = time.perf_counter()
    decoded = decode_message_mf4(input_mf4, dbc, version)
    decoded_count = sum(1 for _ in decoded.iter_channels(raw=True))
    sampled = resample_mdf(decoded, interval, version)
    if sampled is not decoded:
        decoded.close()
    sampled_count = sum(1 for _ in sampled.iter_channels(raw=True))
    sampled.save(str(output), overwrite=True)
    sampled.close()
    return {
        "interval_seconds": interval,
        "decoded_channels": decoded_count,
        "output_channels": sampled_count,
        "processing_seconds": round(time.perf_counter() - started, 6),
        "peak_rss_platform_units": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "output": str(output),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mf4", type=Path, help="CAN message MF4 input")
    parser.add_argument("dbc", type=Path, help="matching CAN DBC")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output")
    parser.add_argument("--version", default="4.11", help="asammdf output version")
    args = parser.parse_args()
    if not args.mf4.is_file() or not args.dbc.is_file():
        parser.error("both MF4 and DBC paths must exist")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for interval, name in ((1.0, "sampled_1s.mf4"), (0.5, "sampled_0_5s.mf4")):
        results.append(run_one(args.mf4, args.dbc, interval, args.output_dir / name, args.version))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
