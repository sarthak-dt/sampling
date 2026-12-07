"""Min, median, and max sampling used when a message file becomes a signal file."""
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sampling"))

from ca_signal_resample import (
    CONVERSION_SAMPLED_MARKER,
    classify_channel,
    comment_has_conversion_sampling,
    pick_bin_value,
    reduce_channel,
    resample_mdf,
    stamp_comment,
)


def _values_in(timestamps, samples, start, end):
    timestamps = np.asarray(timestamps, dtype=float)
    samples = np.asarray(samples, dtype=float)
    chosen = samples[(timestamps >= start) & (timestamps < end)]
    return chosen[np.isfinite(chosen)]


class PickBinTests(unittest.TestCase):
    def test_flat_continuous_keeps_min_median_and_max(self):
        values = np.array([9.0, 10.0, 10.0, 10.5, 11.0])
        self.assertEqual(classify_channel(values), "continuous")
        kept = pick_bin_value(values, "continuous")
        self.assertIn(9.0, kept)
        self.assertIn(10.0, kept)
        self.assertIn(11.0, kept)

    def test_spike_and_valley_are_both_kept(self):
        # The old one-value rule kept only 80 and erased the dip to 0.
        values = np.array([10.0, 10.0, 0.0, 10.0, 80.0])
        kept = pick_bin_value(values, "continuous")
        self.assertIn(0.0, kept)
        self.assertIn(10.0, kept)
        self.assertIn(80.0, kept)

    def test_short_fault_is_kept(self):
        values = np.array([0, 0, 0, 0, 1])
        self.assertEqual(classify_channel(values), "discrete")
        kept = pick_bin_value(values, "discrete")
        self.assertIn(0, kept)
        self.assertIn(1, kept)

    def test_unchanged_state_stays(self):
        values = np.array([1, 1, 1, 1])
        kept = pick_bin_value(values, "discrete")
        self.assertEqual(list(kept), [1])

    def test_counter_keeps_the_start_and_the_end(self):
        values = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 100,
                           110, 120, 130, 140, 150, 160, 170])
        self.assertEqual(classify_channel(values), "counter")
        kept = pick_bin_value(values, "counter")
        self.assertIn(10, kept)
        self.assertIn(90, kept)
        self.assertIn(170, kept)

    def test_each_second_keeps_its_own_extremes(self):
        timestamps = np.array([0.0, 0.4, 1.0, 1.4])
        samples = np.array([10.0, 80.0, 5.0, 5.0])
        reduced_ts, reduced = reduce_channel(timestamps, samples, 0.0, 1.0, 2, "continuous")
        first = _values_in(reduced_ts, reduced, 0.0, 1.0)
        second = _values_in(reduced_ts, reduced, 1.0, 2.0)
        self.assertIn(10.0, first)
        self.assertIn(80.0, first)
        self.assertIn(5.0, second)

    def test_unsorted_time_still_keeps_the_peak(self):
        timestamps = np.array([0.8, 0.0, 0.2, 1.2])
        samples = np.array([80.0, 10.0, 10.0, 4.0])
        reduced_ts, reduced = reduce_channel(timestamps, samples, 0.0, 1.0, 2, "continuous")
        first = _values_in(reduced_ts, reduced, 0.0, 1.0)
        second = _values_in(reduced_ts, reduced, 1.0, 2.0)
        self.assertIn(10.0, first)
        self.assertIn(80.0, first)
        self.assertEqual(list(second), [4.0])

    def test_small_noise_keeps_both_ends(self):
        values = np.array([10.0, 10.2, 9.8, 10.1, 9.9, 10.0, 10.3])
        kept = pick_bin_value(values, "continuous")
        self.assertIn(9.8, kept)
        self.assertIn(10.0, kept)
        self.assertIn(10.3, kept)

    def test_recovered_spike_is_kept(self):
        values = np.array([10, 10, 10, 10, 90, 10, 10, 10])
        kept = pick_bin_value(values, "continuous")
        self.assertIn(10, kept)
        self.assertIn(90, kept)

    def test_gear_change_is_kept(self):
        values = np.array([3, 3, 3, 3, 3, 4])
        self.assertEqual(classify_channel(values), "discrete")
        kept = pick_bin_value(values, "discrete")
        self.assertIn(3, kept)
        self.assertIn(4, kept)

    def test_decreasing_counter_keeps_both_ends(self):
        values = np.arange(200, 50, -1)
        self.assertEqual(classify_channel(values), "counter")
        kept = pick_bin_value(values, "counter")
        self.assertIn(200, kept)
        self.assertIn(51, kept)

    def test_half_second_grid_splits_the_spike(self):
        timestamps = np.array([0.0, 0.2, 0.6, 0.8])
        samples = np.array([1.0, 1.0, 50.0, 1.0])
        reduced_ts, reduced = reduce_channel(timestamps, samples, 0.0, 0.5, 2, "continuous")
        first = _values_in(reduced_ts, reduced, 0.0, 0.5)
        second = _values_in(reduced_ts, reduced, 0.5, 1.0)
        self.assertEqual(list(first), [1.0])
        self.assertIn(50.0, second)
        self.assertIn(1.0, second)

    def test_non_finite_time_is_ignored(self):
        timestamps = np.array([np.nan, 0.1, 0.2])
        samples = np.array([999.0, 10.0, 10.0])
        _, reduced = reduce_channel(timestamps, samples, 0.0, 1.0, 1, "continuous")
        finite = reduced[np.isfinite(reduced)]
        self.assertEqual(list(finite), [10.0])


class MarkerTests(unittest.TestCase):
    def test_stamp_replaces_an_older_interval(self):
        text = stamp_comment(f"note\n{CONVERSION_SAMPLED_MARKER}1", 0.5)
        self.assertIn(f"{CONVERSION_SAMPLED_MARKER}0.5", text)
        self.assertNotIn(f"{CONVERSION_SAMPLED_MARKER}1\n", text + "\n")
        self.assertTrue(comment_has_conversion_sampling(text))


class MdfRoundTripTests(unittest.TestCase):
    def test_saved_file_keeps_the_peak_and_the_marker(self):
        from asammdf import MDF, Signal

        source = MDF(version="4.11")
        source.append([
            Signal(
                samples=np.array([10.0, 10.0, 10.0, 80.0, 5.0, 5.0]),
                timestamps=np.array([0.0, 0.25, 0.5, 0.75, 1.1, 1.6]),
                name="EngineSpeed",
                unit="rpm",
            )
        ])
        reduced = resample_mdf(source, 1.0, "4.11")
        self.assertTrue(comment_has_conversion_sampling(reduced.header.subject))
        saved_channels = list(reduced.iter_channels(raw=True))
        self.assertEqual(len(saved_channels), 1)
        self.assertTrue(comment_has_conversion_sampling(saved_channels[0].comment))
        # 0.75 s spike and the 10 rpm floor of that second both survive.
        # The next second keeps its own 5.
        values = np.asarray(saved_channels[0].samples, dtype=float)
        self.assertIn(80.0, values)
        self.assertIn(10.0, values)
        self.assertIn(5.0, values)

        fd, path = tempfile.mkstemp(suffix=".mf4")
        os.close(fd)
        try:
            reduced.save(path, overwrite=True)
            opened = MDF(path)
            try:
                self.assertTrue(comment_has_conversion_sampling(opened.header.subject))
                filtered = opened.filter(channels=["EngineSpeed"])
                try:
                    self.assertTrue(
                        comment_has_conversion_sampling(filtered.header.comment)
                        or any(
                            comment_has_conversion_sampling(ch.comment)
                            for ch in filtered.iter_channels()
                        )
                    )
                finally:
                    filtered.close()
            finally:
                opened.close()
        finally:
            source.close()
            reduced.close()
            if os.path.exists(path):
                os.remove(path)

    def test_gaps_and_reappend_keep_the_marker(self):
        """The saved signal file is a second MDF built by appending channels.

        A channel that starts late leaves NaN bins. That append, and a
        channel conversion, must not fail — a failure there drops the whole
        file back to linear interpolation.
        """
        from asammdf import MDF, Signal
        from asammdf.blocks.conversion_utils import from_dict

        source = MDF(version="4.11")
        speed = Signal(
            samples=np.array([10.0, 10.0, 80.0, 10.0]),
            timestamps=np.array([0.0, 0.2, 0.4, 0.6]),
            name="EngineSpeed",
            unit="rpm",
        )
        late = Signal(
            samples=np.array([1.0, 0.0]),
            timestamps=np.array([1.2, 1.4]),
            name="FaultBit",
            unit="",
        )
        late.conversion = from_dict({"1": "On", "0": "Off"})
        source.append([speed])
        source.append([late])
        reduced = resample_mdf(source, 1.0, "4.11")

        saved = MDF(version="4.11")
        saved.header.subject = reduced.header.subject
        grouped = {}
        for ch in reduced.iter_channels(raw=True):
            grouped.setdefault(ch.group_index, []).append(ch)
        for grp_idx in sorted(grouped):
            saved.append(grouped[grp_idx])

        fd, path = tempfile.mkstemp(suffix=".mf4")
        os.close(fd)
        try:
            saved.save(path, overwrite=True)
            opened = MDF(path)
            try:
                self.assertTrue(comment_has_conversion_sampling(opened.header.subject))
                by_name = {ch.name: np.asarray(ch.samples, dtype=float) for ch in opened.iter_channels(raw=True)}
                self.assertIn(80.0, by_name["EngineSpeed"])
                self.assertIn(10.0, by_name["EngineSpeed"])
                self.assertTrue(np.isnan(by_name["FaultBit"][0]))
                self.assertEqual(by_name["FaultBit"][1], 1.0)
            finally:
                opened.close()
        finally:
            source.close()
            reduced.close()
            saved.close()
            if os.path.exists(path):
                os.remove(path)

    def test_unsorted_channel_does_not_clip_the_peak(self):
        from asammdf import MDF, Signal

        source = MDF(version="4.11")
        # The peak is the earliest time, stored last in the array.
        source.append([
            Signal(
                samples=np.array([10.0, 10.0, 10.0, 70.0]),
                timestamps=np.array([0.4, 0.6, 0.8, 0.1]),
                name="EngineSpeed",
                unit="rpm",
            )
        ])
        reduced = resample_mdf(source, 1.0, "4.11")
        try:
            values = np.asarray(list(reduced.iter_channels(raw=True))[0].samples, dtype=float)
            self.assertIn(70.0, values)
            self.assertTrue(comment_has_conversion_sampling(reduced.header.subject))
        finally:
            source.close()
            reduced.close()


if __name__ == "__main__":
    unittest.main()
