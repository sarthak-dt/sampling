import unittest

import numpy as np

from sampling_validation.graphs import create_interactive_chart, nice_tick_step, readable_tick_step


class InteractiveGraphTests(unittest.TestCase):
    def test_single_method_graph_exposes_timestamp_and_value_hover(self):
        timestamps = np.array([0.0, 0.5, 1.0])
        values = np.array([10.0, 20.0, 15.0])
        figure, graph_timestamps, graph_values = create_interactive_chart(
            timestamps, values, "EngineSpeed", "rpm"
        )
        self.assertEqual(len(figure.data), 1)
        self.assertEqual(list(figure.data[0].x), timestamps.tolist())
        self.assertEqual(list(figure.data[0].y), values.tolist())
        self.assertIn("Timestamp", figure.data[0].hovertemplate)
        self.assertIn("Value", figure.data[0].hovertemplate)
        self.assertTrue(figure.data[0].connectgaps)
        np.testing.assert_array_equal(graph_timestamps, timestamps)
        np.testing.assert_array_equal(graph_values, values)

    def test_large_trace_display_keeps_original_peak_timestamp(self):
        timestamps = np.arange(40000, dtype=float)
        values = np.zeros(40000)
        values[10123] = 500
        _, plotted_timestamps, plotted_values = create_interactive_chart(timestamps, values, "Peak")
        self.assertLessEqual(len(plotted_values), 30000)
        peak = int(np.argmax(plotted_values))
        self.assertEqual(plotted_timestamps[peak], 10123.0)
        self.assertEqual(plotted_values[peak], 500.0)

    def test_byte_channels_are_json_serializable_for_plotly(self):
        values = np.array([b"idle", b"active"], dtype=object)
        figure, _, plotted_values = create_interactive_chart(
            np.array([0.0, 1.0]), values, "OperatingState"
        )
        encoded = figure.to_json()
        self.assertIn("idle", encoded)
        self.assertIn("active", encoded)
        self.assertEqual(plotted_values.tolist(), ["idle", "active"])

    def test_sparse_trace_uses_markers_for_isolated_values(self):
        figure, _, _ = create_interactive_chart(
            np.arange(5, dtype=float),
            np.array([np.nan, 12.0, np.nan, np.nan, 18.0]),
            "SparseSignal",
        )
        self.assertEqual(figure.data[0].mode, "lines+markers")
        self.assertEqual(figure.data[0].marker.size, 5)
        self.assertTrue(figure.data[0].connectgaps)

    def test_comparison_axes_accept_shared_ranges_and_fixed_tick_spacing(self):
        figure, _, _ = create_interactive_chart(
            np.array([0.0, 40.0, 80.0]),
            np.array([-20.0, 0.0, 20.0]),
            "EngineTorque",
            x_range=[0.0, 80.0],
            y_range=[-40.0, 40.0],
            x_dtick=40,
            y_dtick=20,
        )
        self.assertEqual(list(figure.layout.xaxis.range), [0.0, 80.0])
        self.assertEqual(list(figure.layout.yaxis.range), [-40.0, 40.0])
        self.assertEqual(figure.layout.xaxis.dtick, 40)
        self.assertEqual(figure.layout.yaxis.dtick, 20)

    def test_tick_spacing_is_automatic_by_default_and_never_overcrowded(self):
        figure, _, _ = create_interactive_chart(np.arange(1600.0), np.arange(1600.0), "Long")
        self.assertIsNone(figure.layout.xaxis.dtick)
        self.assertIsNone(figure.layout.yaxis.dtick)
        self.assertIsNone(readable_tick_step(1600, 5))   # 320 labels: the grey band
        self.assertEqual(readable_tick_step(1600, 100), 100)
        self.assertIsNone(readable_tick_step(1600, 0))
        self.assertEqual(nice_tick_step(1600), 200)
        self.assertEqual(nice_tick_step(1.0), 0.1)


if __name__ == "__main__":
    unittest.main()
