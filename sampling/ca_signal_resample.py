"""One-time sampling when a message log is converted to a signal file.

asammdf's ``MDF.resample(raster=...)`` draws a straight line onto a uniform
grid. A spike that sits between two grid points never appears in the file,
and a later graph or computation samples that line again.

This reducer keeps the minimum, the maximum, and the sample nearest the
median in each bin (0.5 s or 1 s). They are stored at the timestamps where
they were measured, so a valley and a spike in the same second both remain.
A flat bin stores that one value. Empty bins stay empty (NaN). Nothing is
interpolated, and no extra number is invented.
"""
import numpy as np

# Written into the MF4 header and each channel comment. Stellar reads it and
# does not sample the file again when a graph, map, or computation is built.
CONVERSION_SAMPLED_MARKER = "DT_CONVERSION_SAMPLED_SEC="

_MAX_BINS = 2_000_000
_DISCRETE_UNIQUE_LIMIT = 16


def stamp_comment(comment, interval_sec):
    """Replace any previous marker and append the conversion interval."""
    text = _comment_text(comment)
    kept = [
        line for line in text.splitlines()
        if not line.strip().startswith(CONVERSION_SAMPLED_MARKER)
    ]
    kept.append(f"{CONVERSION_SAMPLED_MARKER}{format(float(interval_sec), 'g')}")
    return "\n".join(line for line in kept if line != "")


def comment_has_conversion_sampling(comment):
    text = _comment_text(comment)
    return CONVERSION_SAMPLED_MARKER in text


def _comment_text(comment):
    if comment is None:
        return ""
    if isinstance(comment, bytes):
        return comment.decode("utf-8", errors="ignore")
    return str(comment)


def classify_channel(samples):
    """Return 'discrete', 'counter', or 'continuous' from a stride of the channel."""
    arr = np.asarray(samples)
    if arr.size == 0 or arr.dtype.kind not in ("f", "i", "u", "b"):
        return "discrete"
    step = max(1, arr.size // 5000)
    probe = np.asarray(arr[::step])
    if probe.dtype.kind == "f":
        probe = probe[np.isfinite(probe)]
    if probe.size == 0:
        return "discrete"
    uniq = np.unique(probe)
    integer_like = bool(np.all(np.isclose(probe, np.round(probe))))
    # 0/1 faults and small enums (gear, mode). A float trace stays continuous
    # even when the short file only shows a few distinct numbers.
    if probe.dtype.kind == "b" or (integer_like and uniq.size <= _DISCRETE_UNIQUE_LIMIT):
        return "discrete"
    # A counter is an integer that only moves one way (odometer, sequence).
    # A rising float (temperature, rpm) is still a continuous signal.
    diffs = np.diff(probe.astype(np.float64, copy=False))
    if (
        integer_like
        and diffs.size
        and (np.all(diffs >= -1e-9) or np.all(diffs <= 1e-9))
    ):
        return "counter"
    return "continuous"


def pick_bin_value(values, kind=None):
    """Minimum, nearest-to-median sample, and maximum. Duplicates are dropped.

    ``kind`` is accepted so older callers keep working. Numeric bins use the
    same three points for continuous, fault, and counter channels, because
    the low and the high are both part of the measurement.
    """
    del kind
    values = np.asarray(values)
    positions = kept_sample_positions(values)
    if positions.size == 0:
        return np.array([], dtype=np.float64)
    return np.asarray(values[positions])


def kept_sample_positions(values):
    """Indexes of the min, the sample nearest the median, and the max."""
    values = np.asarray(values)
    if values.size == 0:
        return np.array([], dtype=np.int64)
    if values.dtype.kind not in ("f", "i", "u", "b"):
        picked = _pick_discrete(values)
        if isinstance(picked, float) and np.isnan(picked):
            return np.array([], dtype=np.int64)
        matches = np.flatnonzero(np.asarray(values) == picked)
        if matches.size == 0:
            return np.array([0], dtype=np.int64)
        return matches[:1].astype(np.int64, copy=False)

    if values.dtype.kind == "f":
        usable = np.flatnonzero(np.isfinite(values))
    else:
        usable = np.arange(values.size, dtype=np.int64)
    if usable.size == 0:
        return np.array([], dtype=np.int64)
    vals = np.asarray(values[usable], dtype=np.float64)
    min_at = int(np.argmin(vals))
    max_at = int(np.argmax(vals))
    median = float(np.median(vals))
    median_at = int(np.argmin(np.abs(vals - median)))
    chosen = []
    for at in (min_at, median_at, max_at):
        if at not in chosen:
            chosen.append(at)
    return usable[np.asarray(chosen, dtype=np.int64)]


def _pick_discrete(values):
    if values.dtype.kind == "f":
        values = values[np.isfinite(values)]
    if values.size == 0:
        return np.nan
    uniq, counts = np.unique(values, return_counts=True)
    mode = uniq[int(np.argmax(counts))]
    if uniq.size == 1:
        return mode
    # The rare state is the event (a fault bit, a mode blip). Keep that,
    # not the idle value that filled most of the bin.
    other = uniq[uniq != mode]
    other_counts = counts[uniq != mode]
    rare_order = np.argsort(other_counts, kind="mergesort")
    return other[int(rare_order[0])]


def _nan_channel(n_bins, t0, interval_sec, numeric):
    grid = float(t0) + np.arange(max(int(n_bins), 0), dtype=np.float64) * float(interval_sec)
    if numeric:
        samples = np.full(grid.shape, np.nan, dtype=np.float64)
    else:
        samples = np.empty(grid.shape, dtype=object)
        samples[:] = None
    return grid, samples


def reduce_channel(timestamps, samples, t0, interval_sec, n_bins, kind=None):
    """Keep min, median, and max in each bin, at the times they occurred.

    Returns ``(timestamps, samples)``. A bin with no samples is one NaN at
    the bin start, so a gap still breaks the line. ``kind`` is unused.
    """
    del kind
    timestamps = np.asarray(timestamps, dtype=np.float64)
    samples = np.asarray(samples)
    numeric = samples.dtype.kind in ("f", "i", "u", "b")
    if timestamps.size == 0 or samples.size == 0 or samples.shape[0] != timestamps.shape[0]:
        return _nan_channel(n_bins, t0, interval_sec, numeric)
    finite_time = np.isfinite(timestamps)
    timestamps = timestamps[finite_time]
    samples = samples[finite_time]
    if timestamps.size == 0:
        return _nan_channel(n_bins, t0, interval_sec, numeric)
    if timestamps.size > 1 and np.any(np.diff(timestamps) < 0):
        order = np.argsort(timestamps, kind="mergesort")
        timestamps = timestamps[order]
        samples = samples[order]
    idx = np.floor((timestamps - t0) / float(interval_sec) + 1e-12).astype(np.int64)
    valid = (idx >= 0) & (idx < n_bins)
    idx = idx[valid]
    samples = samples[valid]
    timestamps = timestamps[valid]
    grid = float(t0) + np.arange(n_bins, dtype=np.float64) * float(interval_sec)
    if idx.size == 0:
        return _nan_channel(n_bins, t0, interval_sec, numeric)
    cuts = np.flatnonzero(np.diff(idx)) + 1
    starts = np.concatenate(([0], cuts))
    ends = np.concatenate((cuts, [idx.size]))
    slices = {int(idx[start]): (int(start), int(end)) for start, end in zip(starts, ends)}
    out_t = []
    out_v = []
    for bin_index in range(n_bins):
        bounds = slices.get(bin_index)
        if bounds is None:
            out_t.append(float(grid[bin_index]))
            out_v.append(np.nan if numeric else None)
            continue
        start, end = bounds
        bin_ts = timestamps[start:end]
        bin_samples = samples[start:end]
        positions = kept_sample_positions(bin_samples)
        if positions.size == 0:
            out_t.append(float(grid[bin_index]))
            out_v.append(np.nan if numeric else None)
            continue
        order = np.argsort(bin_ts[positions], kind="mergesort")
        for pos in positions[order]:
            out_t.append(float(bin_ts[pos]))
            if numeric:
                out_v.append(float(bin_samples[pos]))
            else:
                out_v.append(bin_samples[pos])
    out_ts = np.asarray(out_t, dtype=np.float64)
    if numeric:
        out_samples = np.asarray(out_v, dtype=np.float64)
    else:
        out_samples = np.asarray(out_v, dtype=object)
    return out_ts, out_samples


def grid_for_span(t0, t1, interval_sec):
    span = float(t1) - float(t0)
    if span < 0:
        raise ValueError("signal time runs backwards")
    n_bins = max(1, int(np.ceil(span / interval_sec - 1e-12)))
    if n_bins > _MAX_BINS:
        raise ValueError(
            f"conversion sampling would create {n_bins} bins; "
            f"interval {interval_sec}s is too fine for this file"
        )
    grid = float(t0) + np.arange(n_bins, dtype=np.float64) * float(interval_sec)
    return grid, n_bins


def _time_bounds(signal_mdf):
    t0 = None
    t1 = None
    for ch in signal_mdf.iter_channels(raw=True):
        ts = getattr(ch, "timestamps", None)
        if ts is None or len(ts) == 0:
            continue
        times = np.asarray(ts, dtype=np.float64)
        times = times[np.isfinite(times)]
        if times.size == 0:
            continue
        # First and last are not the ends when a channel is unsorted.
        first = float(times.min())
        last = float(times.max())
        t0 = first if t0 is None else min(t0, first)
        t1 = last if t1 is None else max(t1, last)
    return t0, t1


def _as_1d(samples):
    arr = np.asarray(samples)
    if arr.dtype.names:
        return None
    if arr.ndim == 1:
        return arr
    if arr.ndim == 2 and arr.shape[1] == 1:
        return arr[:, 0]
    return None


def resample_mdf(signal_mdf, interval_sec, version):
    """Return a new MDF that keeps min, median, and max in each bin."""
    from asammdf import MDF, Signal

    interval_sec = float(interval_sec)
    if interval_sec <= 0:
        raise ValueError("sampling interval must be positive")
    t0, t1 = _time_bounds(signal_mdf)
    if t0 is None:
        return signal_mdf
    _, n_bins = grid_for_span(t0, t1, interval_sec)
    new_mdf = MDF(version=version)
    # subject is a real MDF header field. Putting the marker in the free-text
    # comment makes asammdf write XML it cannot read back.
    marker = stamp_comment("", interval_sec)
    if hasattr(new_mdf.header, "subject"):
        new_mdf.header.subject = marker
    else:
        new_mdf.header.comment = marker
    for ch in signal_mdf.iter_channels(raw=True):
        try:
            sig = _reduce_channel_signal(ch, t0, interval_sec, n_bins)
        except Exception:
            # One bad channel must not send the whole file back to linear
            # interpolation. Keep that channel's own samples.
            sig = _passthrough_signal(ch)
            sig.comment = stamp_comment(getattr(ch, "comment", None), interval_sec)
        try:
            new_mdf.append([sig])
        except Exception:
            continue
    return new_mdf


def _reduce_channel_signal(ch, t0, interval_sec, n_bins):
    from asammdf import Signal

    samples = _as_1d(ch.samples)
    ts = np.asarray(getattr(ch, "timestamps", []), dtype=np.float64)
    if samples is None:
        sig = _passthrough_signal(ch)
    else:
        kind = classify_channel(samples)
        reduced_ts, reduced = reduce_channel(
            ts, samples, t0, interval_sec, n_bins, kind
        )
        sig = Signal(
            samples=reduced,
            timestamps=reduced_ts,
            name=ch.name,
            unit=ch.unit or "",
        )
    if getattr(ch, "conversion", None) is not None:
        sig.conversion = ch.conversion
    try:
        if getattr(ch, "source", None) is not None:
            sig.source = ch.source
    except Exception:
        pass
    sig.comment = stamp_comment(getattr(ch, "comment", None), interval_sec)
    return sig


def _passthrough_signal(ch):
    from asammdf import Signal

    return Signal(
        samples=np.asarray(ch.samples),
        timestamps=np.asarray(getattr(ch, "timestamps", []), dtype=np.float64),
        name=ch.name,
        unit=ch.unit or "",
    )
