"""Sampling interval for message → signal conversion (seconds). Matches UI sampling_rate."""
from decimal import Decimal, InvalidOperation


def parse_signal_sampling_rate_sec(raw):
    """
    UI sends sampling_rate as a string key (e.g. '1', '0.5') meaning seconds per sample.
    Returns None when unset/invalid (no resampling — native decode rate).
    """
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        val = float(Decimal(text))
    except (InvalidOperation, ValueError):
        return None
    if val <= 0:
        return None
    return val