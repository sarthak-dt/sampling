#!/usr/bin/env python3
"""Streamlit UI for independent CAN decoding and sampling validation."""
from __future__ import annotations

import shutil
import tempfile
import uuid
import math
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from sampling_validation.constants import METHOD_DEFINITIONS
from sampling_validation.exports import read_signal, write_all_signals_csv, write_combined_csv, write_signal_csv
from sampling_validation.formatting import format_file_size
from sampling_validation.graphs import create_interactive_chart, nice_tick_step, readable_tick_step
from sampling_validation.processing import process_files
from sampling_validation.reports import generate_reports
from sampling_validation.statistics import calculate_statistics

ROOT = Path(__file__).resolve().parent
TEMP_BASE = Path(tempfile.gettempdir()) / "sampling_validation_utility_runs"
COLORS = ("#3277c8", "#15966a", "#d58a22")


def _session_id():
    if "validation_session_id" not in st.session_state:
        st.session_state["validation_session_id"] = uuid.uuid4().hex
    return st.session_state["validation_session_id"]


def _session_root():
    return TEMP_BASE / _session_id()


def _copy_upload(upload, destination):
    destination = Path(destination)
    with destination.open("wb") as output:
        output.write(upload.getbuffer())
    return destination


def _signal_catalog(run):
    catalog = {}
    for method_key, _, _, _ in METHOD_DEFINITIONS:
        for descriptor in run["methods"][method_key]["signals"]:
            catalog.setdefault(descriptor["id"], descriptor)
    return catalog


def _descriptor(run, method_key, signal_id):
    return next(
        (item for item in run["methods"][method_key]["signals"] if item["id"] == signal_id),
        None,
    )


def _format_stat(value):
    return "—" if value is None else f"{value:,.6g}"


def _download_file(label, path, filename, mime, key):
    with Path(path).open("rb") as artifact:
        st.download_button(label, data=artifact, file_name=filename, mime=mime, key=key)


def _clean_current_run():
    root = _session_root().resolve()
    previous_runs = st.session_state.get("validation_runs", [])
    if not previous_runs and st.session_state.get("validation_run"):
        previous_runs = [st.session_state["validation_run"]]
    for previous in previous_runs:
        run_dir = Path(previous["run_dir"]).resolve()
        if run_dir.parent == root and run_dir.exists():
            shutil.rmtree(run_dir)
    st.session_state.pop("validation_runs", None)
    st.session_state.pop("validation_run", None)


def _shared_signal_axis_ranges(run, signal_id):
    """Full data range across all method outputs, rounded out to tidy bounds."""
    min_time = max_time = min_value = max_value = None
    for method_key, _, _, _ in METHOD_DEFINITIONS:
        descriptor = _descriptor(run, method_key, signal_id)
        if descriptor is None:
            continue
        timestamps, values, _ = read_signal(run["methods"][method_key]["path"], descriptor)
        finite_times = timestamps[np.isfinite(timestamps)]
        if finite_times.size:
            lo, hi = float(finite_times.min()), float(finite_times.max())
            min_time = lo if min_time is None else min(min_time, lo)
            max_time = hi if max_time is None else max(max_time, hi)
        numeric = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float)
        finite_values = numeric[np.isfinite(numeric)]
        if finite_values.size:
            lo, hi = float(finite_values.min()), float(finite_values.max())
            min_value = lo if min_value is None else min(min_value, lo)
            max_value = hi if max_value is None else max(max_value, hi)
        del timestamps, values, finite_times, numeric, finite_values

    return {"x_range": _rounded_bounds(min_time, max_time), "y_range": _rounded_bounds(min_value, max_value)}


def _rounded_bounds(low, high):
    if low is None:
        return None
    if low == high:
        return [low - 1.0, high + 1.0]
    step = nice_tick_step(high - low)
    # round() removes float noise such as 0.30000000000000004 from the inputs.
    return [round(math.floor(low / step) * step, 9), round(math.ceil(high / step) * step, 9)]


def _reset_axis(defaults):
    st.session_state.update(defaults)


def _axis_controls(run, signal_id, full_ranges):
    """From / To / spacing inputs per axis; returns the settings for all graphs."""
    scope = uuid.uuid5(uuid.NAMESPACE_URL, f"{run['run_dir']}|{signal_id}").hex[:12]
    result, defaults = {}, {}
    for axis, label in (("x", "X-axis (seconds)"), ("y", "Y-axis (signal value)")):
        full = full_ranges[f"{axis}_range"]
        result[f"{axis}_range"], result[f"{axis}_dtick"] = full, None
        if full is None:  # text or empty signal: nothing numeric to scale
            continue
        keys = {name: f"{axis}_axis_{name}_{scope}" for name in ("from", "to", "step")}
        defaults.update({keys["from"]: full[0], keys["to"]: full[1], keys["step"]: 0.0})
        for name, key in keys.items():
            st.session_state.setdefault(key, defaults[key])
        increment = nice_tick_step(full[1] - full[0])
        columns = st.columns(3)
        low = columns[0].number_input(f"{label}: from", step=increment, format="%g", key=keys["from"])
        high = columns[1].number_input(f"{label}: to", step=increment, format="%g", key=keys["to"])
        spacing = columns[2].number_input(
            f"{label}: spacing (0 = automatic)", min_value=0.0, step=increment, format="%g", key=keys["step"],
        )
        if low >= high:
            st.warning(f"{label}: 'from' must be smaller than 'to'. Showing the full range.")
            low, high = full
        result[f"{axis}_range"] = [low, high]
        result[f"{axis}_dtick"] = readable_tick_step(
            high - low, spacing,
            # Long timestamps such as 1,210,048 s need about twice the room.
            max_ticks=10 if axis == "x" and max(abs(low), abs(high)) >= 100_000 else 20,
        )
        if spacing and result[f"{axis}_dtick"] is None:
            st.caption(f"{label}: a spacing of {spacing:g} gives too many labels for this range, so automatic spacing is used.")
    if defaults:
        st.button("Reset axes to full range", on_click=_reset_axis, args=(defaults,), key="reset_axes")
    return result


def _render_method(run, method_key, title, data_source, signal_id, color, run_dir, axis_ranges):
    method = run["methods"][method_key]
    descriptor = _descriptor(run, method_key, signal_id)
    with st.container(border=True):
        heading, badge = st.columns([3, 2])
        heading.subheader(title)
        badge.caption(f"Statistics from: {data_source}")
        if descriptor is None:
            st.warning("This signal is absent from this output.")
            stats = None
        else:
            timestamps, values, unit = read_signal(method["path"], descriptor)
            stats = calculate_statistics(values)
            figure, display_timestamps, display_values = create_interactive_chart(
                timestamps,
                values,
                descriptor["name"],
                unit,
                color,
                title=title,
                x_range=axis_ranges["x_range"],
                y_range=axis_ranges["y_range"],
                x_dtick=axis_ranges["x_dtick"],
                y_dtick=axis_ranges["y_dtick"],
            )
            st.plotly_chart(
                figure,
                width="stretch",
                key=f"graph_{method_key}_{uuid.uuid5(uuid.NAMESPACE_URL, signal_id).hex[:12]}",
            )
            del display_timestamps, display_values, figure
            metric_cols = st.columns(5)
            for col, name in zip(metric_cols, ("Minimum", "Maximum", "Mean", "Median", "Standard deviation")):
                col.metric(name, _format_stat(stats[name]))
            display_note = " · graph display keeps each bucket's minimum and maximum" if len(values) > 30000 and values.dtype.kind in "fiu" else ""
            if stats["Finite numeric points"] < stats["Data points"]:
                display_note += " · lines bridge empty bins for display; exported values remain unchanged"
            st.caption(f"{stats['Data points']:,} values · {stats['Finite numeric points']:,} finite numeric values · {unit or 'no unit'}{display_note}")
            del timestamps, values

        columns = st.columns([1, 1, 1.35, 2])
        if descriptor is not None:
            safe_name = "".join(c if c.isalnum() or c in "-_." else "_" for c in descriptor["name"])
            csv_path = run_dir / f"{method_key}_{safe_name}.csv"
            if not csv_path.exists():
                write_signal_csv(method["path"], descriptor, csv_path)
            widget_signal_id = uuid.uuid5(uuid.NAMESPACE_URL, signal_id).hex[:12]
            with columns[0]:
                _download_file("Download signal CSV", csv_path, csv_path.name, "text/csv", f"csv_{method_key}_{widget_signal_id}")
        else:
            columns[0].button("Signal CSV unavailable", disabled=True, key=f"csv_missing_{method_key}_{signal_id}")
        with columns[1]:
            mf4_label = "Download complete decoded MF4" if method_key == "no_sampling" else "Download complete sampled MF4"
            _download_file(mf4_label, method["path"], f"{method_key}.mf4", "application/octet-stream", f"mf4_{method_key}")
        all_csv_path = run_dir / f"{method_key}_all_signals.csv"
        with columns[2]:
            if not all_csv_path.is_file() and st.button("Prepare all-signals CSV", key=f"prepare_all_csv_{method_key}"):
                with st.spinner("Exporting all output channels to CSV…"):
                    write_all_signals_csv(method["path"], all_csv_path)
                st.success(f"All-signals CSV is ready ({format_file_size(all_csv_path.stat().st_size)}).")
            if all_csv_path.is_file():
                _download_file("Download all-signals CSV", all_csv_path, all_csv_path.name, "text/csv", f"all_csv_{method_key}")
        output_format = Path(run["input_info"]["mf4_name"]).suffix.upper().lstrip(".")
        output_label = f"Decoded output ({output_format})" if method_key == "no_sampling" else "Sampled MF4"
        columns[2].caption(f"{output_label}: {format_file_size(method['size'])} · {method['channel_count']:,} output channels")
        if method_key != "no_sampling" and "processing_seconds" in method:
            columns[2].caption(f"Sampling run time: {method['processing_seconds']:.3f} s")
        elif method_key == "no_sampling" and "decode_seconds" in method:
            columns[2].caption(f"DBC decode run time: {method['decode_seconds']:.3f} s")


def main():
    favicon = ROOT / "branding" / "favicon.ico"
    icon = ROOT / "branding" / "stellar_icon.svg"
    st.set_page_config(page_title="Sampling Validation · Stellar", page_icon=str(favicon), layout="wide")
    st.markdown(
        """<style>
        .block-container{max-width:1180px;padding-top:1.6rem}
        div[data-testid='stMetric']{background:#f8fafc;padding:9px;border-radius:8px}
        .stellar-icon{width:62px;height:62px;padding:7px;border:1px solid #dce9f8;
        border-radius:15px;background:linear-gradient(145deg,#fff 12%,#eaf3ff 100%);
        box-shadow:0 3px 12px #17365d12;display:flex;align-items:center;justify-content:center}
        .stellar-icon img{width:100%;height:100%;object-fit:contain}
        .brand-status{background:#eff6ff;border:1px solid #d7e8ff;border-radius:10px;
        padding:10px 14px;color:#1d5b9d;font-size:13px}
        </style>""",
        unsafe_allow_html=True,
    )
    brand, title, status = st.columns([0.65, 4, 2])
    import base64

    encoded_icon = base64.b64encode(icon.read_bytes()).decode("ascii")
    brand.markdown(
        f'<div class="stellar-icon"><img src="data:image/svg+xml;base64,{encoded_icon}" alt="Stellar AI"></div>',
        unsafe_allow_html=True,
    )
    title.title("Sampling Validation")
    status.markdown('<div class="brand-status">Stellar AI<br><strong>Sampling validation utility</strong></div>', unsafe_allow_html=True)
    st.write("Compare raw CAN decoding with Pankaj Sir's original 1-second and 0.5-second sampling implementation.")

    with st.container(border=True):
        st.subheader("Input files")
        log_uploads = st.file_uploader(
            "CAN log files (MF4, BLF, ASC)", type=["mf4", "dat", "blf", "asc"],
            accept_multiple_files=True, key="mf4_upload",
        )
        dbc_uploads = st.file_uploader(
            "Matching DBC file(s)", type=["dbc"], accept_multiple_files=True, key="dbc_upload",
        )
        log_uploads = log_uploads or []
        dbc_uploads = dbc_uploads or []
        dbc_for_log = {}
        for log_index, log_file in enumerate(log_uploads):
            stem = Path(log_file.name).stem.casefold()
            matches = [index for index, dbc_file in enumerate(dbc_uploads) if Path(dbc_file.name).stem.casefold() == stem]
            if len(matches) == 1:
                dbc_for_log[log_index] = matches[0]
            elif len(dbc_uploads) == 1:
                dbc_for_log[log_index] = 0
            elif dbc_uploads:
                labels = [dbc_file.name for dbc_file in dbc_uploads]
                selected = st.selectbox(
                    f"DBC for {log_file.name}", range(len(labels)),
                    index=matches[0] if len(matches) == 1 else 0,
                    format_func=lambda index, labels=labels: labels[index],
                    key=f"dbc_match_{log_index}_{uuid.uuid5(uuid.NAMESPACE_URL, log_file.name).hex[:8]}",
                )
                dbc_for_log[log_index] = selected
        if log_uploads or dbc_uploads:
            st.caption("A DBC with the same filename stem is matched automatically. Otherwise, choose a DBC for each log above; a single DBC is shared across all logs.")
            for log_index, log_file in enumerate(log_uploads):
                selected_dbc = dbc_uploads[dbc_for_log[log_index]] if log_index in dbc_for_log else None
                st.caption(f"{log_file.name} ({format_file_size(log_file.size)}) → {selected_dbc.name if selected_dbc else 'select a DBC'}")
            totals = st.columns(2)
            totals[0].metric("CAN log files / total size", f"{len(log_uploads)} · {format_file_size(sum(item.size for item in log_uploads))}")
            totals[1].metric("DBC files / total size", f"{len(dbc_uploads)} · {format_file_size(sum(item.size for item in dbc_uploads))}")
        upload_signature = [
            (item.name, item.size, getattr(item, "file_id", None), dbc_uploads[dbc_for_log[index]].name if index in dbc_for_log else None,
             dbc_uploads[dbc_for_log[index]].size if index in dbc_for_log else None,
             getattr(dbc_uploads[dbc_for_log[index]], "file_id", None) if index in dbc_for_log else None)
            for index, item in enumerate(log_uploads)
        ]
        start = st.button("Start validation", type="primary", disabled=not (log_uploads and dbc_uploads and len(dbc_for_log) == len(log_uploads)))

        if start:
            _clean_current_run()
            session_root = _session_root()
            session_root.mkdir(parents=True, exist_ok=True)
            progress = st.progress(0, text="Preparing input files")
            runs, failures = [], []
            for index, log_upload in enumerate(log_uploads):
                dbc_upload = dbc_uploads[dbc_for_log[index]]
                run_dir = session_root / uuid.uuid4().hex
                run_dir.mkdir()
                try:
                    with tempfile.TemporaryDirectory(prefix="sampling_validation_input_") as input_temp:
                        log_path = _copy_upload(log_upload, Path(input_temp) / Path(log_upload.name).name)
                        dbc_path = _copy_upload(dbc_upload, Path(input_temp) / Path(dbc_upload.name).name)

                        def update_progress(fraction, message, offset=index):
                            overall = (offset + fraction) / max(1, len(log_uploads))
                            progress.progress(min(99, max(0, int(overall * 100))), text=f"{log_upload.name}: {message}")

                        run = process_files(log_path, dbc_path, run_dir, progress=update_progress)
                    run["input_info"] = {
                        "mf4_name": log_upload.name, "dbc_name": dbc_upload.name,
                        "mf4_size": log_upload.size, "dbc_size": dbc_upload.size,
                        "mf4_file_id": getattr(log_upload, "file_id", None),
                        "dbc_file_id": getattr(dbc_upload, "file_id", None),
                    }
                    run["run_dir"] = str(run_dir)
                    run["manifest_path"] = str(run_dir / "run_manifest.json")
                    runs.append(run)
                except Exception as exc:
                    shutil.rmtree(run_dir, ignore_errors=True)
                    failures.append(f"{log_upload.name}: {exc}")
            st.session_state["validation_runs"] = runs
            st.session_state["validation_upload_signature"] = upload_signature
            progress.progress(100, text="Batch processing finished")
            for message in failures:
                st.error(f"Could not process input: {message}")
            if runs:
                st.success(f"Processed {len(runs)} of {len(log_uploads)} CAN log file(s).")

    runs = st.session_state.get("validation_runs", [])
    if runs and st.session_state.get("validation_upload_signature") != upload_signature:
        _clean_current_run()
        runs = []
    run = None
    if runs:
        if len(runs) == 1:
            run = runs[0]
        else:
            run_index = st.selectbox(
                "Results for CAN log", range(len(runs)),
                format_func=lambda index: runs[index]["input_info"]["mf4_name"], key="result_log_select",
            )
            run = runs[run_index]
    if not run:
        st.info("Upload one or more MF4, BLF, or ASC CAN logs and their matching DBC files, then start validation.")
        return

    if run["errors"]:
        for message in run["errors"]:
            st.warning(message)
    st.caption(
        f"Total processing: {run['processing_seconds']:.2f} s · Peak memory: "
        f"{run['peak_memory_platform_units']:,} platform units (KiB on Linux)."
    )
    st.subheader("Decode and sampling comparison")
    st.caption("No sampling preserves the decoded output. The other two outputs use the original sampler at their labeled interval.")
    st.caption("Hover over a graph line to inspect its timestamp and value. Use the legend to show or hide methods.")
    st.caption("Complete MF4 downloads contain all channels. Prepare an all-signals CSV for every method (one row per channel sample, preserving each channel's timestamp); the signal CSV contains only the selected parameter.")

    catalog = _signal_catalog(run)
    if not catalog:
        st.error("The DBC produced no one-dimensional signals to display.")
        return
    signal_id = st.selectbox(
        "Signal for all three methods",
        options=list(catalog),
        format_func=lambda value: catalog[value]["label"],
    )

    full_ranges = _shared_signal_axis_ranges(run, signal_id)
    axis_ranges = _axis_controls(run, signal_id, full_ranges)
    st.caption("These settings apply to all three graphs. They change only the view; statistics, downloads, and reports always use the full data.")
    for index, (method_key, title, _, data_source) in enumerate(METHOD_DEFINITIONS):
        _render_method(
            run, method_key, title, data_source, signal_id, COLORS[index],
            Path(run["run_dir"]), axis_ranges,
        )

    st.info("No sampling shows every decoded point. Each sampled graph keeps the minimum, the measured value nearest the median, and the maximum in each interval. The 0.5-second bins are narrower, so they usually retain more detail than 1-second bins. Lines connect retained measurements for readability; this is visual only. MF4/CSV outputs still keep empty-bin NaNs and do not add interpolated values.")

    st.subheader("Combined selected-signal CSV")
    st.caption("Exact timestamps are outer-joined. Unmatched values stay blank; duplicate timestamps are paired by their original occurrence order. No interpolation, rounding, or fabricated values are added.")
    method_signals = {}
    for method_key, _, _, _ in METHOD_DEFINITIONS:
        descriptor = _descriptor(run, method_key, signal_id)
        if descriptor is not None:
            timestamps, values, _ = read_signal(run["methods"][method_key]["path"], descriptor)
            method_signals[method_key] = {"timestamps": timestamps, "values": values}
        else:
            method_signals[method_key] = None
    combined_path = Path(run["run_dir"]) / f"combined_{uuid.uuid5(uuid.NAMESPACE_URL, signal_id).hex}.csv"
    if not combined_path.exists():
        write_combined_csv(method_signals, combined_path)
    del method_signals
    _download_file("Download combined selected-signal CSV", combined_path, f"{catalog[signal_id]['name']}_comparison.csv", "text/csv", "combined_csv")

    st.subheader("Download validation report")
    report_key = uuid.uuid5(uuid.NAMESPACE_URL, signal_id).hex
    report_dir = Path(run["run_dir"]) / "reports" / report_key
    report_paths = {
        "html": report_dir / "sampling_validation_report.html",
        "word": report_dir / "sampling_validation_report.docx",
        "pdf": report_dir / "sampling_validation_report.pdf",
    }
    if not all(path.is_file() for path in report_paths.values()):
        report_paths = generate_reports(run, signal_id, report_dir)
    report_cols = st.columns(3)
    with report_cols[0]:
        _download_file("HTML report", report_paths["html"], report_paths["html"].name, "text/html", "report_html")
    with report_cols[1]:
        _download_file("Word report", report_paths["word"], report_paths["word"].name, "application/vnd.openxmlformats-officedocument.wordprocessingml.document", "report_word")
    with report_cols[2]:
        _download_file("PDF report", report_paths["pdf"], report_paths["pdf"].name, "application/pdf", "report_pdf")
    st.caption(f"Temporary run files are stored under {run['run_dir']} for this Streamlit session.")


if __name__ == "__main__":
    main()
