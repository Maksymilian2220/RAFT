import csv
from types import SimpleNamespace

import matplotlib
import numpy as np
from matplotlib.axes import Axes

import plot_three_raft_methods as plotter
import run_Raft as runner

matplotlib.use("Agg")


def test_export_platform_means(tmp_path):
    metrics = {}
    for dof in runner.DOFS:
        metrics[f"{dof}_RA"] = np.array([1.0, 2.0], dtype=complex)
        metrics[f"{dof}_std"] = 1.5
        metrics[f"{dof}_avg"] = {"roll": -3, "pitch": 2, "yaw": 0}.get(dof, 8)
        for key in runner.NACELLE_CHANNELS[dof]:
            metrics[key] = np.array([1.0, 2.0], dtype=complex)
    model = SimpleNamespace(results={
        "freq_rad": np.array([1.0, 2.0]), "case_metrics": [[metrics]],
    })
    case = {"rank": 1, "case_index": 1, "probability": 0.1, "hs": 1, "tp": 2}
    timing = dict.fromkeys(("load_design_s", "analyze_unloaded_s",
                            "analyze_cases_s", "total_s"), 1)
    path = tmp_path / "result.csv"
    runner.write_one_case_csv(path, model, timing, case)
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    means = {(row["location"], row["response"], row["dof"]): float(row["mean"])
             for row in rows if row["mean"]}
    assert len(rows) == 36
    assert means == {("platform", "position", "roll"): -3,
                     ("platform", "position", "pitch"): 2,
                     ("platform", "position", "yaw"): 0}


def test_mean_rms_and_old_csv(tmp_path, monkeypatch, capsys):
    rows = [{"location": "platform", "response": "position", "dof": dof,
             "mean": str(mean), "standard_deviation": str(std)}
            for dof, mean, std in (("roll", -3, 4), ("pitch", 0, 2),
                                   ("yaw", 2, 0))]
    old_rows = [{key: value for key, value in row.items() if key != "mean"}
                for row in rows]
    channels = {"Rotation 1": np.array([-2., -4.]),
                "Rotation 2": np.array([359., 1.]),
                "Rotation 3": np.array([2., 2.])}
    monkeypatch.setattr(plotter, "OUTPUT_DIR", tmp_path)
    calls = []
    original_bar = Axes.bar

    def record_bar(axis, x, height, *args, **kwargs):
        calls.append((kwargs.get("label"), np.asarray(height)))
        return original_bar(axis, x, height, *args, **kwargs)

    monkeypatch.setattr(Axes, "bar", record_bar)
    plotter.plot_platform_rotation_statistics(
        {"Strip theory": rows, "Potential theory": old_rows},
        {"platform": (np.arange(2), channels)},
    )
    np.testing.assert_allclose(calls[0][1], [-3, 0, 2])
    np.testing.assert_allclose(calls[1][1], [-3, 0, 2])
    np.testing.assert_allclose(calls[2][1], [5, 2, 2])
    np.testing.assert_allclose(calls[3][1], [np.sqrt(10), 1, 2])
    assert all(label != "Potential theory" for label, _ in calls)
    assert ("Mean rotations unavailable for Potential theory"
            in capsys.readouterr().out)
    assert (tmp_path / "platform_rotation_mean.png").is_file()
    assert (tmp_path / "platform_rotation_total_rms.png").is_file()