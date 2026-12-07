import unittest

import numpy as np

from sampling_validation.statistics import calculate_statistics


class StatisticsTests(unittest.TestCase):
    def test_finite_values_calculated_from_method_output(self):
        result = calculate_statistics(np.array([1.0, 2.0, 3.0, np.nan]))
        self.assertEqual(result["Minimum"], 1.0)
        self.assertEqual(result["Maximum"], 3.0)
        self.assertEqual(result["Mean"], 2.0)
        self.assertEqual(result["Median"], 2.0)
        self.assertEqual(result["Standard deviation"], 1.0)
        self.assertEqual(result["Data points"], 4)
        self.assertEqual(result["Finite numeric points"], 3)

    def test_single_value_has_zero_sample_standard_deviation(self):
        result = calculate_statistics(np.array([7]))
        self.assertEqual(result["Standard deviation"], 0.0)


if __name__ == "__main__":
    unittest.main()
