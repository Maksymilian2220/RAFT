import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from OrcaFlex_Validation.Analysis import (
    compare_response_levels as comparison,
)


class ResponseLevelTests(unittest.TestCase):
    def test_platform_filter_uses_primary_wave_displacement_only(self):
        rows = [
            {"family": "VolTurnUS", "quantity": "displacement",
             "channel_set": "Dynamic"},
            {"family": "VolTurnUS", "quantity": "displacement",
             "channel_set": "Primary WF"},
            {"family": "VolTurnUS", "quantity": "acceleration",
             "channel_set": "global translation"},
            {"family": "Nacelle", "quantity": "displacement",
             "channel_set": "Dynamic"},
        ]
        selected = comparison.comparable_platform_rows(rows)
        self.assertEqual(len(selected), 2)
        self.assertTrue(all(row["family"] == "VolTurnUS" for row in selected))
        self.assertFalse(any(
            row["quantity"] == "displacement"
            and row["channel_set"] != "Primary WF"
            for row in selected
        ))

    def test_band_limited_sinusoid_and_raft_integral(self):
        time = np.arange(10000) * 0.1
        signal = 2.0 * np.cos(2.0 * np.pi * 0.1 * time)
        observed = comparison.band_limited_std(time, signal, 0.001, 0.15)
        self.assertAlmostEqual(observed, np.sqrt(2.0), places=6)
        self.assertAlmostEqual(
            comparison.raft_spectral_std([0.1, 0.2, 0.3], [1, 1, 1], 0.2),
            np.sqrt(0.4 * np.pi), places=10,
        )

    def test_regular_angular_acceleration_and_duplicate_seeds(self):
        time = np.arange(1601) * 0.1
        signal = np.cos(2.0 * np.pi * time / 8.0)
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / f"seed_{seed}.csv" for seed in (1, 2)]
            for path in paths:
                with path.open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(
                        ["Time", "Dynamic x", "x angular acceleration"])
                    writer.writerows(zip(time, signal, signal * np.pi / 180.0))
            case = {
                "case_id": "regular_test",
                "settings": {"spectrum": "regular", "wave_period_s": 8.0, "wave_height_m": 0.4},
                "seeds": {"1": {"floater": paths[0]}, "2": {"floater": paths[1]}},
            }
            response = {dof: {"frequency": [0.1, 0.125, 0.15]}
                        for dof in comparison.DOFS}
            selected = {
                dof: {"selected_frequency_hz": 0.125, "wave_amplitude_m": 0.1,
                      "displacement_amplitude": 0.5, "acceleration_amplitude": 0.2}
                for dof in comparison.DOFS
            }
            rows, repeated = comparison.compare_case(case, response, selected)
            angular = next(
                row for row in rows if row["quantity"] == "acceleration")
            self.assertAlmostEqual(angular["orcaflex"], 1.0, places=10)
            self.assertAlmostEqual(angular["raft"], 0.4, places=10)
            self.assertEqual(angular["unit"], "deg/s^2")
            self.assertEqual(len(repeated), 1)


if __name__ == "__main__":
    unittest.main()
