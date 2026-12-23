"""Tests for the PM/JONSWAP sensitivity calculations."""

import unittest

import numpy as np

from examples.spectrum_sensitivity import load_states, spectrum_diagnostics


class SpectrumSensitivityTests(unittest.TestCase):
    def test_states_are_available(self):
        states = load_states()
        self.assertGreaterEqual(len(states), 4)
        self.assertEqual(states[0]["state_id"], "most_probable")

    def test_spectrum_preserves_height_and_peak_period(self):
        checks = spectrum_diagnostics(2.0, 8.0, 1.0)
        self.assertAlmostEqual(checks["hs_reconstructed_m"], 2.0, places=6)
        self.assertAlmostEqual(checks["tp_reconstructed_s"], 8.0, delta=0.01)
        self.assertGreater(checks["tz_s"], 0.0)

    def test_peakedness_changes_bandwidth(self):
        pm = spectrum_diagnostics(2.0, 8.0, 1.0)
        peaked = spectrum_diagnostics(2.0, 8.0, 5.0)
        self.assertGreater(peaked["tz_s"], pm["tz_s"])


if __name__ == "__main__":
    unittest.main()
