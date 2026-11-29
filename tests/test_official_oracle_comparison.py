# This file is part of gxtb-rs.
"""Reference absence is neither a failed prediction nor a passing comparison."""
import unittest
from validation.oracle.scripts.oracle160 import BARS, compare_block, comparison_status

class OracleComparisonStatus(unittest.TestCase):
    def test_complete_comparison(self):
        values = {key: 0.0 for key in BARS}
        block = {"gxtb_rs": {"exit": 0}, "comparison": compare_block(values, values)}
        self.assertEqual(comparison_status({"input": block, "optimized": block})["status"], "PASS")

    def test_missing_reference_is_excluded_not_failed(self):
        values = {key: 0.0 for key in BARS}
        reference = dict(values, dispersion_eh=None)
        comparison = compare_block(reference, values)
        self.assertIsNone(comparison["dispersion_eh"]["pass"])
        block = {"gxtb_rs": {"exit": 0}, "comparison": comparison}
        result = comparison_status({"input": block, "optimized": block})
        self.assertEqual(result["status"], "PASS_AVAILABLE")
        self.assertEqual(result["problems"], [])
        self.assertEqual(len(result["excluded"]), 2)

    def test_missing_calculation_cannot_pass(self):
        values = {key: 0.0 for key in BARS}
        block = {"gxtb_rs": {"exit": 1}, "comparison": compare_block(values, {})}
        self.assertEqual(comparison_status({"input": block, "optimized": block})["status"], "UNRESOLVED")

    def test_shape_mismatch_cannot_pass(self):
        values = {key: 0.0 for key in BARS}
        ours = dict(values, charges=[0.0, 0.0])
        self.assertFalse(compare_block(values, ours)["charges"]["pass"])

if __name__ == "__main__":
    unittest.main()
