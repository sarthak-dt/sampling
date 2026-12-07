import unittest

import numpy as np

from sampling_validation.exports import combined_signal_frame


class ExactTimestampAlignmentTests(unittest.TestCase):
    def test_unmatched_timestamps_remain_blank_without_interpolation(self):
        output = combined_signal_frame({
            "no_sampling": {"timestamps": [0.0, 0.5, 1.0], "values": [10, 20, 30]},
            "sampling_1_sec": {"timestamps": [0.0, 1.0], "values": [11, 31]},
            "sampling_0_5_sec": {"timestamps": [0.5], "values": [21]},
        })
        self.assertEqual(output["timestamp"].tolist(), [0.0, 0.5, 1.0])
        self.assertEqual(output.loc[0, "no_sampling"], 10)
        self.assertEqual(output.loc[0, "sampling_1_sec"], 11)
        self.assertTrue(np.isnan(output.loc[0, "sampling_0_5_sec"]))
        self.assertEqual(output.loc[1, "sampling_0_5_sec"], 21)
        self.assertTrue(np.isnan(output.loc[1, "sampling_1_sec"]))

    def test_duplicate_timestamps_pair_by_occurrence_order(self):
        output = combined_signal_frame({
            "no_sampling": {"timestamps": [1.0, 1.0], "values": [10, 20]},
            "sampling_1_sec": {"timestamps": [1.0], "values": [11]},
            "sampling_0_5_sec": None,
        })
        self.assertEqual(output["no_sampling"].tolist(), [10, 20])
        self.assertEqual(output["sampling_1_sec"].iloc[0], 11)
        self.assertTrue(np.isnan(output["sampling_1_sec"].iloc[1]))
        self.assertTrue(output["sampling_0_5_sec"].isna().all())

    def test_invalid_timestamps_are_not_matched_to_each_other(self):
        output = combined_signal_frame({
            "no_sampling": {"timestamps": [np.nan], "values": [10]},
            "sampling_1_sec": {"timestamps": [np.nan], "values": [11]},
            "sampling_0_5_sec": None,
        })
        self.assertEqual(len(output), 2)
        self.assertTrue(output["timestamp"].isna().all())


if __name__ == "__main__":
    unittest.main()
