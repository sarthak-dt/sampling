"""End-to-end checks against the bundled real J1939 message MF4 and DBC."""
import tempfile
import unittest
from pathlib import Path

import cantools
import numpy as np
import pandas as pd
from asammdf import MDF

from sampling_validation.constants import METHOD_DEFINITIONS
from sampling_validation.exports import combined_signal_frame, read_signal, write_all_signals_csv, write_combined_csv, write_signal_csv
from sampling_validation.graphs import chart_png, create_chart
from sampling_validation.processing import process_files
from sampling_validation.reports import generate_reports
from sampling_validation.statistics import calculate_statistics

PROJECT = Path(__file__).resolve().parents[1]
MF4 = PROJECT / "samples" / "J1939_demo_input.MF4"
DBC = PROJECT / "samples" / "J1939_Demo_v1_0.dbc"


class RealJ1939PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="sampling_validation_test_")
        cls.output = Path(cls.temp.name) / "outputs"
        cls.progress = []
        cls.result = process_files(MF4, DBC, cls.output, progress=lambda pct, message: cls.progress.append((pct, message)))
        cls.signal = next(
            item for item in cls.result["methods"]["no_sampling"]["signals"]
            if item["name"] == "EngineSpeed"
        )

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_real_dbc_decode_has_expected_channels_units_and_samples(self):
        decoded = self.result["methods"]["no_sampling"]
        self.assertEqual(decoded["channel_count"], 2)
        self.assertEqual({s["name"] for s in decoded["signals"]}, {"EngineSpeed", "WheelBasedVehicleSpeed"})
        self.assertEqual(self.signal["unit"], "rpm")
        timestamps, values, _ = read_signal(decoded["path"], self.signal)
        self.assertEqual(len(values), 19584)
        self.assertEqual(len(timestamps), len(values))
        self.assertTrue(np.isfinite(values).all())
        self.assertTrue(np.all((values >= 0) & (values <= 8031.875)))

    def test_engine_speed_matches_direct_cantools_dbc_decode(self):
        database = cantools.database.load_file(str(DBC))
        messages_by_pgn = {message.frame_id & 0x03FFFF00: message for message in database.messages}
        with MDF(str(MF4)) as source:
            frame_ids = source.get("CAN_DataFrame.ID", group=0)
            payloads = source.get("CAN_DataFrame.DataBytes", group=0)
            expected = {}
            for timestamp, frame_id, data in zip(frame_ids.timestamps, frame_ids.samples, payloads.samples):
                message = messages_by_pgn.get(int(frame_id) & 0x03FFFF00)
                if message is None or message.name != "EEC1":
                    continue
                decoded = message.decode(bytes(data), decode_choices=False)
                expected[float(timestamp)] = float(decoded["EngineSpeed"])
        actual_t, actual_v, _ = read_signal(self.result["methods"]["no_sampling"]["path"], self.signal)
        comparisons = [(t, v) for t, v in zip(actual_t, actual_v) if float(t) in expected]
        self.assertGreaterEqual(len(comparisons), 100)
        for timestamp, value in comparisons[:100]:
            self.assertAlmostEqual(float(value), expected[float(timestamp)], places=9)

    def test_both_intervals_keep_original_observations_in_their_bins(self):
        raw_t, raw_v, _ = read_signal(self.result["methods"]["no_sampling"]["path"], self.signal)
        raw_pairs = {(float(t), float(v)) for t, v in zip(raw_t, raw_v)}
        t0 = float(np.min(raw_t))
        for method_key, interval in (("sampling_1_sec", 1.0), ("sampling_0_5_sec", 0.5)):
            with self.subTest(interval=interval):
                method = self.result["methods"][method_key]
                desc = next(item for item in method["signals"] if item["name"] == "EngineSpeed")
                sampled_t, sampled_v, _ = read_signal(method["path"], desc)
                self.assertLess(len(sampled_v), len(raw_v))
                for timestamp, value in zip(sampled_t, sampled_v):
                    self.assertIn((float(timestamp), float(value)), raw_pairs)
                    bin_index = np.floor((timestamp - t0) / interval + 1e-12)
                    self.assertGreaterEqual(bin_index, 0)
                    self.assertLess(timestamp, t0 + (bin_index + 1) * interval + 1e-9)
                bins, counts = np.unique(np.floor((sampled_t - t0) / interval + 1e-12), return_counts=True)
                self.assertLessEqual(int(counts.max()), 3)

    def test_statistics_match_each_actual_method_output(self):
        for method_key, _, _, _ in METHOD_DEFINITIONS:
            descriptor = next(item for item in self.result["methods"][method_key]["signals"] if item["name"] == "EngineSpeed")
            _, values, _ = read_signal(self.result["methods"][method_key]["path"], descriptor)
            actual = calculate_statistics(values)
            finite = values[np.isfinite(values)]
            self.assertEqual(actual["Minimum"], float(np.min(finite)))
            self.assertEqual(actual["Maximum"], float(np.max(finite)))
            self.assertEqual(actual["Mean"], float(np.mean(finite)))
            self.assertEqual(actual["Median"], float(np.median(finite)))
            self.assertEqual(actual["Standard deviation"], float(np.std(finite, ddof=1)))

    def test_graph_csv_mdf_and_reports_are_generated(self):
        method_signals = {}
        for method_key, _, _, _ in METHOD_DEFINITIONS:
            method = self.result["methods"][method_key]
            descriptor = next(item for item in method["signals"] if item["name"] == "EngineSpeed")
            timestamps, values, unit = read_signal(method["path"], descriptor)
            figure = create_chart(timestamps, values, "EngineSpeed", unit)
            self.assertTrue(figure.axes[0].lines)
            png = chart_png(timestamps, values, "EngineSpeed", unit)
            self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))
            csv_path = Path(self.temp.name) / f"{method_key}.csv"
            write_signal_csv(method["path"], descriptor, csv_path)
            csv_data = pd.read_csv(csv_path, float_precision="round_trip")
            self.assertEqual(len(csv_data), len(values))
            self.assertEqual(list(csv_data.columns), ["timestamp", "EngineSpeed"])
            self.assertTrue(np.allclose(csv_data["timestamp"], timestamps, equal_nan=True))
            self.assertTrue(np.allclose(csv_data["EngineSpeed"], values, equal_nan=True))
            with MDF(method["path"]) as saved:
                self.assertGreater(len(saved.groups), 0)
                saved_signal = saved.get(descriptor["name"], group=descriptor["group"], index=descriptor["index"])
                self.assertTrue(np.array_equal(saved_signal.timestamps, timestamps))
                self.assertTrue(np.allclose(saved_signal.samples, values, equal_nan=True))
            method_signals[method_key] = {"timestamps": timestamps, "values": values}

        combined_path = Path(self.temp.name) / "combined.csv"
        write_combined_csv(method_signals, combined_path)
        combined = pd.read_csv(combined_path, float_precision="round_trip")
        self.assertEqual(list(combined.columns), ["timestamp", "no_sampling", "sampling_1_sec", "sampling_0_5_sec"])
        combined["_occurrence"] = combined.groupby("timestamp", dropna=False).cumcount()
        for method_key, column in (("no_sampling", "no_sampling"), ("sampling_1_sec", "sampling_1_sec"), ("sampling_0_5_sec", "sampling_0_5_sec")):
            source = method_signals[method_key]
            source_frame = pd.DataFrame({"timestamp": source["timestamps"], "value": source["values"]})
            source_frame["_occurrence"] = source_frame.groupby("timestamp", dropna=False).cumcount()
            merged = source_frame.merge(combined[["timestamp", "_occurrence", column]], on=["timestamp", "_occurrence"], how="left")
            self.assertTrue(np.allclose(merged["value"], merged[column], equal_nan=True))

        paths = generate_reports(self.result, self.signal["id"], Path(self.temp.name) / "reports")
        self.assertTrue(paths["html"].read_text(encoding="utf-8").startswith("<!doctype html>"))
        self.assertTrue(paths["word"].read_bytes().startswith(b"PK"))
        self.assertTrue(paths["pdf"].read_bytes().startswith(b"%PDF"))
        self.assertIn("Standard deviation", paths["html"].read_text(encoding="utf-8"))

    def test_progress_and_run_metadata_are_recorded(self):
        self.assertGreaterEqual(len(self.progress), 5)
        self.assertEqual(set(self.result["methods"]), {"no_sampling", "sampling_1_sec", "sampling_0_5_sec"})
        self.assertEqual(self.result["errors"], [])
        self.assertGreater(self.result["processing_seconds"], 0)

    def test_all_signals_csv_preserves_every_decoded_channel_sample(self):
        path = self.output / "all_decoded_signals.csv"
        write_all_signals_csv(self.result["methods"]["no_sampling"]["path"], path)
        exported = pd.read_csv(path)
        with MDF(self.result["methods"]["no_sampling"]["path"]) as decoded:
            expected_rows = sum(len(signal.samples) for signal in decoded.iter_channels())
        self.assertEqual(len(exported), expected_rows)
        self.assertEqual(set(exported["channel"]), {"EngineSpeed", "WheelBasedVehicleSpeed"})
        self.assertEqual(set(exported.columns), {"timestamp", "channel", "unit", "group_index", "channel_index", "value"})


if __name__ == "__main__":
    unittest.main()
