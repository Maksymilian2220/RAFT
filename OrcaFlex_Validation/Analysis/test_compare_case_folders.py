import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from OrcaFlex_Validation.Analysis import compare_case_folders as batch
from OrcaFlex_Validation.Analysis import plot_case_results as plot_results


def write_export(path: Path, period: float = 8.0) -> tuple[np.ndarray, float]:
    time = np.arange(1601) * 0.1
    frequency = 1.0 / period
    amplitude = 0.25
    phase = np.deg2rad(22.0)
    columns = ("Dynamic x", "Dynamic y", "Dynamic z", "Dynamic Rx", "Dynamic Ry", "Dynamic Rz")
    values = np.column_stack([
        0.2 * index + amplitude * np.cos(2.0 * np.pi * frequency * time + phase)
        for index in range(len(columns))
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("Time", *columns))
        writer.writerows(np.column_stack((time, values)))
    return time, amplitude


class DiscoveryTests(unittest.TestCase):
    def test_pairs_suffixes_caps_seeds_and_reports_incomplete_pairs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            case_dir = root / "JONSWAP_gamma1_Dir0_Hs2m_Tp8s"
            case_dir.mkdir()
            for name in (
                "IEA15MW_Dir0_Hs2m_Tp8s_1.csv",
                "VolTurnUS_Dir0_Hs2m_Tp8s_1.csv",
                "IEA15MW_Dir0_Hs2m_Tp8s_2.csv",
                "IEA15MW_Dir0_Hs2m_Tp8s_3.csv",
            ):
                (case_dir / name).touch()

            case = batch.discover_cases(root, max_seeds=2)[0]
            self.assertEqual(list(case["seeds"]), ["1", "2"])
            self.assertEqual(case["seed_count"], 2)
            self.assertEqual(case["missing_seed_families"], {"2": ["VolTurnUS"]})
            self.assertEqual(case["settings"]["gamma"], 1.0)

    def test_rejects_seed_limit_above_six(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                batch.discover_cases(Path(directory), max_seeds=7)

    def test_filename_spectrum_conflict_prefers_pm_and_preserves_labels(self):
        settings = batch.parse_settings(
            "Regular_Dir0_Hs2.125_Tp6.375",
            ["IEA15MW_VolturnUS_PM_Hs2.125_Tp6.375_01.csv"],
            default_wind=17.1,
        )
        self.assertEqual(settings["spectrum"], "PM")
        self.assertEqual(settings["spectrum_labels"], ["regular", "PM"])
        self.assertTrue(settings["spectrum_label_conflict"])
        self.assertEqual(settings["gamma"], 1.0)


class MetricTests(unittest.TestCase):
    def test_summary_uses_two_sigma_amplitude_for_irregular_responses(self):
        rows = [
            {
                "case_id": "pm_test",
                "export_family": "floater",
                "channel_set": "Dynamic",
                "dof": "surge",
                "metric_type": "irregular_statistics",
                "seed": "1",
                "std": "0.5",
                "raft_spectral_std": "0.25",
            }
        ]
        irregular, regular = plot_results.summarize(rows)
        self.assertFalse(regular)
        self.assertEqual(irregular[0]["amplitude_level_mean"], 1.0)
        self.assertEqual(irregular[0]["raft_amplitude_level"], 0.5)

    def test_regular_harmonic_is_scaled_from_raft_component(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "regular.csv"
            _, expected_amplitude = write_export(path)
            case = {
                "case_id": "regular_test",
                "settings": {
                    "spectrum": "regular",
                    "wave_period_s": 8.0,
                    "wave_height_m": 0.4,
                },
                "seeds": {"1": {"floater": path}},
            }
            raft_data = {
                "selected": {
                    dof: {"amplitude": 0.5, "wave_amplitude_m": 0.1}
                    for dof in batch.DOFS
                },
                "full": {},
            }
            rows = batch._metric_rows(case, raft_data)
            self.assertEqual(len(rows), len(batch.DOFS))
            self.assertEqual(rows[0]["metric_type"], "regular_harmonic")
            self.assertAlmostEqual(rows[0]["harmonic_amplitude"], expected_amplitude, places=10)
            self.assertAlmostEqual(rows[0]["raft_amplitude_scaled"], 1.0, places=10)

    def test_irregular_case_reports_welch_variance_and_raft_integral(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "irregular.csv"
            _, expected_amplitude = write_export(path)
            case = {
                "case_id": "pm_test",
                "settings": {
                    "spectrum": "PM",
                    "wave_period_s": 8.0,
                    "wave_height_m": 2.0,
                },
                "seeds": {"1": {"VolTurnUS": path}},
            }
            full = {
                dof: [
                    {"frequency_hz": 0.1, "displacement_psd": 1.0},
                    {"frequency_hz": 0.2, "displacement_psd": 1.0},
                    {"frequency_hz": 0.3, "displacement_psd": 1.0},
                ]
                for dof in batch.DOFS
            }
            rows = batch._metric_rows(case, {"selected": {}, "full": full})
            self.assertEqual(rows[0]["metric_type"], "irregular_statistics")
            self.assertAlmostEqual(rows[0]["spectral_std"], expected_amplitude / np.sqrt(2.0), delta=0.01)
            self.assertGreater(rows[0]["raft_spectral_std"], 0.0)


if __name__ == "__main__":
    unittest.main()