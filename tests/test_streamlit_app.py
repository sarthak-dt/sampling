import json
import shutil
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

PROJECT = Path(__file__).resolve().parents[1]
TEMP_ROOT = Path("/tmp/sampling_validation_utility_runs")


class StreamlitAppTests(unittest.TestCase):
    def test_upload_process_and_download_sections_render_without_errors(self):
        app = AppTest.from_file(str(PROJECT / "app.py")).run()
        mf4 = (PROJECT / "samples" / "J1939_demo_input.MF4").read_bytes()
        dbc = (PROJECT / "samples" / "J1939_Demo_v1_0.dbc").read_bytes()
        app.get("file_uploader")[0].set_value(("J1939_demo_input.MF4", mf4, "application/octet-stream"))
        app.get("file_uploader")[1].set_value(("J1939_Demo_v1_0.dbc", dbc, "text/plain"))
        app.run()
        app.button[0].click().run()
        try:
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(len(app.error), 0)
            self.assertEqual(len(app.warning), 0)
            labels = [item.label for item in app.get("download_button")]
            self.assertEqual(len(app.get("plotly_chart")), 3)
            self.assertEqual(labels.count("Download signal CSV"), 3)
            self.assertEqual(labels.count("Download complete decoded MF4") + labels.count("Download complete sampled MF4"), 3)
            self.assertEqual([item.label for item in app.button].count("Prepare all-signals CSV"), 3)
            self.assertIn("Download combined selected-signal CSV", labels)
            self.assertIn("HTML report", labels)
            self.assertIn("Word report", labels)
            self.assertIn("PDF report", labels)
            self.assertTrue(any("Hover over a graph line" in item.value for item in app.caption))
            self.assertTrue(any("minimum, the measured value nearest the median" in item.value for item in app.info))
            captions = [item.value for item in app.caption]
            self.assertTrue(any("Decoded output (MF4):" in value and "output channels" in value for value in captions))
            self.assertTrue(any("Sampled MF4:" in value and "output channels" in value for value in captions))
            metric_values = [item.value for item in app.metric]
            self.assertTrue(any(value.endswith("MB") for value in metric_values if isinstance(value, str)))
            def axis_input(text):
                return next(item for item in app.number_input if item.label == text)

            def layouts():
                return [json.loads(item.proto.spec)["layout"] for item in app.get("plotly_chart")]

            full_to = axis_input("X-axis (seconds): to").value
            full_from = axis_input("X-axis (seconds): from").value
            axis_input("X-axis (seconds): from").set_value(full_from + 20)
            axis_input("X-axis (seconds): to").set_value(full_from + 120)
            axis_input("X-axis (seconds): spacing (0 = automatic)").set_value(25.0)
            axis_input("Y-axis (signal value): from").set_value(0.0)
            app.run()
            for layout in layouts():
                self.assertEqual(layout["xaxis"]["range"], [full_from + 20, full_from + 120])
                self.assertEqual(layout["xaxis"]["dtick"], 25)
                self.assertEqual(layout["yaxis"]["range"][0], 0)
            axis_input("X-axis (seconds): spacing (0 = automatic)").set_value(1.0).run()
            self.assertTrue(all("dtick" not in layout["xaxis"] for layout in layouts()))
            axis_input("X-axis (seconds): to").set_value(full_from).run()
            self.assertEqual(len(app.warning), 1)
            next(item for item in app.button if item.label == "Reset axes to full range").click().run()
            self.assertEqual(len(app.warning), 0)
            self.assertTrue(all(layout["xaxis"]["range"] == [full_from, full_to] for layout in layouts()))
            self.assertEqual(len(app.exception), 0)
            prepare_csv = next(item for item in app.button if item.label == "Prepare all-signals CSV")
            prepare_csv.click().run()
            self.assertIn("Download all-signals CSV", [item.label for item in app.get("download_button")])
        finally:
            for result in app.session_state.get("validation_runs", []):
                run_dir = Path(result["run_dir"]).resolve()
                temp_root = TEMP_ROOT.resolve()
                if run_dir.parent.parent == temp_root and run_dir.exists():
                    shutil.rmtree(run_dir.parent)


if __name__ == "__main__":
    unittest.main()
