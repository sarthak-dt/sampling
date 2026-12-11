"""Signal chart creation for the UI and downloadable reports."""
import io
import math
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "sampling_validation_mpl"))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)


MAX_AXIS_TICKS = 20  # more labels than this overlap into an unreadable band


def nice_tick_step(span, target_ticks=10):
    """Smallest 1/2/5 x 10^n step that gives at most ``target_ticks`` intervals."""
    if not math.isfinite(span) or span <= 0:
        return 1.0
    raw = span / target_ticks
    magnitude = 10.0 ** math.floor(math.log10(raw))
    for factor in (1, 2, 5):
        if factor * magnitude >= raw * (1 - 1e-9):
            return factor * magnitude
    return 10 * magnitude


def readable_tick_step(span, requested, max_ticks=MAX_AXIS_TICKS):
    """Return the requested step, or None (automatic) if unset or too dense."""
    if not requested or requested <= 0 or span / requested > max_ticks:
        return None
    return requested


def _display_points(timestamps, values, max_points=30000):
    """Decimate display-only numeric traces, retaining each bucket's extrema."""
    timestamps = np.asarray(timestamps)
    values = np.asarray(values)
    if values.size <= max_points or values.dtype.kind not in "fiu":
        return timestamps, values
    bucket_count = max(1, max_points // 2)
    boundaries = np.linspace(0, values.size, bucket_count + 1, dtype=np.int64)
    keep = []
    numeric = values.astype(np.float64, copy=False)
    for left, right in zip(boundaries[:-1], boundaries[1:]):
        if right <= left:
            continue
        span = numeric[left:right]
        finite = np.flatnonzero(np.isfinite(span))
        if not finite.size:
            continue
        keep.extend((left + int(finite[np.argmin(span[finite])]), left + int(finite[np.argmax(span[finite])])))
    keep = np.unique(np.asarray(keep, dtype=np.int64))
    return timestamps[keep], values[keep]


def _ordered_display_points(timestamps, values):
    timestamps = np.asarray(timestamps)
    values = np.asarray(values)
    order = np.argsort(timestamps, kind="mergesort")
    return _display_points(timestamps[order], values[order])


def _plotly_safe_values(values):
    """Convert byte samples to display strings; never pass bytes to Plotly JSON."""
    values = np.asarray(values)
    if values.dtype.kind == "S":
        return np.char.decode(values, "utf-8", errors="replace")
    if values.dtype.kind != "O":
        return values
    safe = []
    for value in values:
        if isinstance(value, (bytes, bytearray, memoryview, np.bytes_)):
            safe.append(bytes(value).decode("utf-8", errors="replace"))
        elif isinstance(value, np.generic):
            safe.append(value.item())
        elif value is None or isinstance(value, (str, int, float, bool)):
            safe.append(value)
        else:
            safe.append(str(value))
    return np.asarray(safe, dtype=object)


def create_interactive_chart(
    timestamps, values, signal_name, unit="", color="#3277c8", title=None,
    x_range=None, y_range=None, x_dtick=None, y_dtick=None,
):
    """Return a Plotly figure plus its display-only timestamp/value arrays.

    ``x_dtick``/``y_dtick`` of None lets Plotly choose a readable spacing,
    which also adapts when the user zooms.
    """
    import plotly.graph_objects as go

    x, y = _ordered_display_points(timestamps, values)
    y = _plotly_safe_values(y)
    numeric_values = pd.to_numeric(pd.Series(y), errors="coerce").to_numpy(dtype=float)
    visible_values = int(np.isfinite(numeric_values).sum())
    trace_mode = "lines+markers" if visible_values <= 2500 else "lines"
    figure = go.Figure()
    figure.add_trace(go.Scattergl(
        x=x,
        y=y,
        mode=trace_mode,
        name=signal_name,
        line={"color": color, "width": 1.6},
        marker={"color": color, "size": 5},
        # Visual-only connections between retained observations; the output
        # signal still keeps NaNs for empty bins and no values are added.
        connectgaps=True,
        hovertemplate="Timestamp: %{x:.6f} s<br>Value: %{y}<extra></extra>",
    ))
    figure.update_layout(
        title=title or signal_name,
        xaxis_title="Timestamp (seconds)",
        yaxis_title=f"{signal_name} ({unit})" if unit else signal_name,
        hovermode="x",
        height=360,
        margin={"l": 20, "r": 20, "t": 50, "b": 20},
        legend={"orientation": "h", "y": 1.12},
    )
    figure.update_xaxes(showgrid=True, gridcolor="#e8edf3", range=x_range, dtick=x_dtick, nticks=8, tickangle=0,
                        automargin=True, title_standoff=10,
                        exponentformat="none")
    figure.update_yaxes(showgrid=True, gridcolor="#e8edf3", range=y_range, dtick=y_dtick, nticks=12,
                        automargin=True, title_standoff=10)
    return figure, x, y


def create_chart(timestamps, values, signal_name, unit="", color="#3277c8", title=None):
    import matplotlib.pyplot as plt

    timestamps = np.asarray(timestamps)
    values = np.asarray(values)
    order = np.argsort(timestamps, kind="mergesort")
    timestamps = timestamps[order]
    values = values[order]
    x, y = _display_points(timestamps, values)
    numeric = pd.to_numeric(pd.Series(y), errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(numeric) & np.isfinite(np.asarray(x, dtype=float))
    fig, ax = plt.subplots(figsize=(9, 3.2), dpi=120)
    ax.plot(np.asarray(x)[valid], numeric[valid], color=color, linewidth=1.0)
    ax.set_title(title or signal_name)
    ax.set_xlabel("Timestamp (seconds)")
    ax.set_ylabel(f"{signal_name} ({unit})" if unit else signal_name)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    return fig


def chart_png(timestamps, values, signal_name, unit="", color="#3277c8", title=None):
    fig = create_chart(timestamps, values, signal_name, unit, color, title)
    output = io.BytesIO()
    fig.savefig(output, format="png", bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(fig)
    return output.getvalue()
