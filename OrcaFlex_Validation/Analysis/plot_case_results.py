"""Create summary tables and plots from compare_case_folders.py outputs."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DOFS = ("surge", "sway", "heave", "roll", "pitch", "yaw")
UNITS = {dof: "m" if index < 3 else "deg" for index, dof in enumerate(DOFS)}
DEFAULT_RESULTS = (
    Path(__file__).resolve().parents[1] / "Comparison" / "all_cases"
)


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def _float(row: dict, key: str) -> float | None:
    value = row.get(key)
    return float(value) if value not in (None, "") else None


def summarize(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Aggregate per-seed rows without mixing channel families or conditions."""
    groups = {}
    for row in rows:
        key = (
            row["case_id"], row["export_family"], row["channel_set"],
            row["dof"], row["metric_type"],
        )
        groups.setdefault(key, []).append(row)
    summaries = []
    for key, group in groups.items():
        case_id, family, channel_set, dof, metric_type = key
        metric_key = "harmonic_amplitude" if metric_type == "regular_harmonic" else "std"
        raft_key = "raft_amplitude_scaled" if metric_type == "regular_harmonic" else "raft_spectral_std"
        observed = np.asarray([float(row[metric_key]) for row in group])
        raft_values = [value for row in group if (value := _float(row, raft_key)) is not None]
        wave_values = [value for row in group if (value := _float(row, "wave_amplitude_m")) is not None]
        amplitude_factor = 1.0 if metric_type == "regular_harmonic" else 2.0
        amplitude_values = observed * amplitude_factor
        raft_amplitude_values = np.asarray(raft_values) * amplitude_factor
        summaries.append({
            "case_id": case_id,
            "export_family": family,
            "channel_set": channel_set,
            "dof": dof,
            "unit": UNITS[dof],
            "metric_type": metric_type,
            "seed_count": len({row["seed"] for row in group}),
            "orcaflex_mean": float(np.mean(observed)),
            "orcaflex_sample_sd": float(np.std(observed, ddof=1)) if len(observed) > 1 else 0.0,
            "raft_reference": float(np.mean(raft_values)) if raft_values else None,
            "amplitude_level_mean": float(np.mean(amplitude_values)),
            "amplitude_level_sample_sd": (
                float(np.std(amplitude_values, ddof=1))
                if len(amplitude_values) > 1 else 0.0
            ),
            "raft_amplitude_level": (
                float(np.mean(raft_amplitude_values))
                if len(raft_amplitude_values) else None
            ),
            "wave_amplitude_mean_m": float(np.mean(wave_values)) if wave_values else None,
        })
    irregular = [row for row in summaries if row["metric_type"] == "irregular_statistics"]
    regular = [row for row in summaries if row["metric_type"] == "regular_harmonic"]
    return irregular, regular


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _condition_label(case_id: str) -> str:
    if "1.875m" in case_id:
        return "Hs 1.875\nTp 21.125\nDir 0"
    if "Dir30" in case_id:
        return "Hs 2.375\nTp 18.875\nDir 30"
    if "2.375m" in case_id:
        return "Hs 2.375\nTp 18.875\nDir 0"
    return case_id.replace("_wind", "").replace("_no_wind", "")


def plot_irregular(path: Path, summaries: list[dict]) -> bool:
    selected = [row for row in summaries
                if row["export_family"] == "VolTurnUS"
                and row["channel_set"] == "Primary WF"]
    if not selected:
        selected = [row for row in summaries
                    if row["export_family"] == "IEA15MW"
                    and row["channel_set"] == "Dynamic"]
    cases = sorted({row["case_id"] for row in selected})
    if not cases:
        return False
    figure, axes = plt.subplots(3, 2, figsize=(13, 10), constrained_layout=True)
    positions = np.arange(len(cases))
    for index, axis in enumerate(axes.flat):
        dof = DOFS[index]
        dof_rows = [row for row in selected if row["dof"] == dof]
        observed = [next((row["amplitude_level_mean"] for row in dof_rows
                          if row["case_id"] == case), np.nan) for case in cases]
        errors = [next((row["amplitude_level_sample_sd"] for row in dof_rows
                       if row["case_id"] == case), np.nan) for case in cases]
        reference = [next((row["raft_amplitude_level"] for row in dof_rows
                           if row["case_id"] == case), np.nan) for case in cases]
        width = 0.34
        axis.bar(positions - width / 2, observed, width, yerr=errors,
                 capsize=3, color="tab:orange", label="OrcaFlex")
        axis.bar(positions + width / 2, reference, width,
                 color="tab:blue", label="RAFT")
        axis.set_ylabel(
            f"{dof.capitalize()} equivalent amplitude [{UNITS[dof]}]"
        )
        axis.set_xticks(positions, [_condition_label(case) for case in cases], fontsize=8)
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
        if index == 0:
            axis.legend(fontsize=8)
    figure.savefig(path, dpi=170)
    plt.close(figure)
    return True


def plot_regular(path: Path, summaries: list[dict]) -> bool:
    selected = [row for row in summaries
                if row["export_family"] == "floater"
                and row["channel_set"] == "Dynamic"
                and "Hs0.5395" in row["case_id"]]
    cases = sorted({row["case_id"] for row in selected})
    if not cases:
        return False
    figure, axes = plt.subplots(3, 2, figsize=(12, 9), constrained_layout=True)
    positions = np.arange(len(cases))
    width = 0.34
    for index, axis in enumerate(axes.flat):
        dof = DOFS[index]
        dof_rows = [row for row in selected if row["dof"] == dof]
        observed = [next((row["orcaflex_mean"] for row in dof_rows
                          if row["case_id"] == case), np.nan) for case in cases]
        errors = [next((row["orcaflex_sample_sd"] for row in dof_rows
                       if row["case_id"] == case), np.nan) for case in cases]
        reference = [next((row["raft_reference"] for row in dof_rows
                           if row["case_id"] == case), np.nan) for case in cases]
        axis.bar(positions - width / 2, observed, width, yerr=errors,
                 capsize=3, label="OrcaFlex")
        axis.bar(positions + width / 2, reference, width,
                 label="RAFT")
        axis.set_ylabel(f"{dof.capitalize()} amplitude [{UNITS[dof]}]")
        axis.set_xticks(positions, ["No wind" if "no_wind" in case else "17.1 m/s input"
                                   for case in cases])
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
        if index == 0:
            axis.legend(fontsize=8)
    figure.savefig(path, dpi=170)
    plt.close(figure)
    return True


def plot_pm_singleton(path: Path, summaries: list[dict]) -> bool:
    selected = [row for row in summaries
                if row["metric_type"] == "irregular_statistics"
                and "Hs2.125" in row["case_id"]
                and row["export_family"] == "floater"
                and row["channel_set"] == "Dynamic"]
    if not selected:
        return False
    figure, axes = plt.subplots(3, 2, figsize=(12, 9), constrained_layout=True)
    for index, axis in enumerate(axes.flat):
        dof = DOFS[index]
        row = next((item for item in selected if item["dof"] == dof), None)
        observed = row["amplitude_level_mean"] if row else np.nan
        reference = row["raft_amplitude_level"] if row else np.nan
        axis.bar([0], [observed], width=0.36,
                 label="OrcaFlex")
        axis.bar([1], [reference], width=0.36,
                 label="RAFT")
        axis.set_ylabel(
            f"{dof.capitalize()} equivalent amplitude [{UNITS[dof]}]"
        )
        axis.set_xticks([0, 1], ["OrcaFlex", "RAFT"])
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
        if index == 0:
            axis.legend(fontsize=8)
    figure.savefig(path, dpi=170)
    plt.close(figure)
    return True


def write_markdown(path: Path, irregular: list[dict], regular: list[dict]) -> None:
    lines = [
        "# OrcaFlex / RAFT Results Summary",
        "",
        "> **Preliminary:** these tables and plots use the initial RAFT frequency grid. "
        "The irregular spectral estimates omit frequencies above 0.15 Hz; the 6.375 s "
        "case peak is outside that grid. Recalculate before quantitative conclusions.",
        "",
        "The RAFT model is parked and does not reproduce OrcaFlex controller/aerodynamic "
        "wind histories. Frames, origins, and run-specific settings remain unverified.",
        "",
        "## Irregular Conditions",
        "",
        "Primary platform candidate: VolTurnUS / Primary WF. Irregular-wave amplitude "
        "level is defined here as 2 sigma (half of the conventional response Hs=4 sigma). "
        "It is an equivalent statistical amplitude, not a single-frequency crest amplitude.",
        "",
        "| Condition | DOF | Seeds | OrcaFlex amplitude level, 2 sigma +/- seed SD | RAFT amplitude level, 2 sigma* |",
        "|---|---|---:|---:|---:|",
    ]
    for row in irregular:
        if row["export_family"] != "VolTurnUS" or row["channel_set"] != "Primary WF":
            continue
        raft_value = "n/a" if row["raft_reference"] is None else f"{row['raft_reference']:.4g}"
        lines.append(
            f"| {_condition_label(row['case_id']).replace(chr(10), ', ')} | "
            f"{row['dof']} ({row['unit']}) | {row['seed_count']} | "
            f"{row['amplitude_level_mean']:.4g} +/- "
            f"{row['amplitude_level_sample_sd']:.2g} | "
            f"{row['raft_amplitude_level']:.4g} |"
        )
    lines.extend([
        "",
        "*RAFT reference uses the old 0.15 Hz cutoff and is preliminary.",
        "",
        "## PM-Labeled Singleton",
        "",
        "The folder label says `Regular`, while the export filenames say `PM`. "
        "These results are retained separately; the RAFT peak lies above the old "
        "0.15 Hz cutoff and its spectral reference is invalid until recalculated.",
        "",
        "| Export | DOF | Seeds | OrcaFlex amplitude level, 2 sigma | RAFT amplitude level (invalid) |",
        "|---|---|---:|---:|---:|",
    ])
    for row in irregular:
        if "Hs2.125" not in row["case_id"]:
            continue
        if row["export_family"] != "floater" or row["channel_set"] != "Dynamic":
            continue
        raft_value = "n/a" if row["raft_reference"] is None else f"{row['raft_reference']:.4g}"
        lines.append(
            f"| Floater | {row['dof']} ({row['unit']}) | {row['seed_count']} | "
            f"{row['amplitude_level_mean']:.4g} | "
            f"{row['raft_amplitude_level']:.4g} |"
        )
    lines.extend([
        "",
        "## Regular 16 s Condition",
        "",
        "| Run | DOF | Seeds | OrcaFlex harmonic amplitude mean +/- seed SD | RAFT scaled component* |",
        "|---|---|---:|---:|---:|",
    ])
    for row in regular:
        if row["export_family"] != "floater" or row["channel_set"] != "Dynamic" or "Hs0.5395" not in row["case_id"]:
            continue
        run = "No wind" if "no_wind" in row["case_id"] else "17.1 m/s input"
        raft_value = "n/a" if row["raft_reference"] is None else f"{row['raft_reference']:.4g}"
        lines.append(
            f"| {run} | {row['dof']} ({row['unit']}) | {row['seed_count']} | "
            f"{row['orcaflex_mean']:.4g} +/- {row['orcaflex_sample_sd']:.2g} | {raft_value} |"
        )
    lines.extend([
        "",
        "*RAFT value is scaled from a selected JONSWAP component and is not a pure regular-wave run.",
        "",
        "## Figures",
        "",
        "- `irregular_comparison.png`: irregular equivalent amplitude levels (2 sigma); RAFT remains preliminary.",
        "- `pm_singleton_comparison.png`: PM-labeled singleton amplitude levels; RAFT old-grid value is invalid.",
        "- `regular_16s_comparison.png`: 16 s floater harmonic amplitudes versus preliminary RAFT component scaling.",
        "- `summary_all_families.csv`: grouped summaries for all available export families and channel sets.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    args = parser.parse_args()
    result_dir = args.results.resolve()
    rows = read_rows(result_dir / "per_seed_metrics.csv")
    irregular, regular = summarize(rows)
    write_csv(result_dir / "summary_all_families.csv", irregular + regular)
    plot_irregular(result_dir / "irregular_comparison.png", irregular)
    plot_regular(result_dir / "regular_16s_comparison.png", regular)
    plot_pm_singleton(result_dir / "pm_singleton_comparison.png", irregular)
    write_markdown(result_dir / "results_summary.md", irregular, regular)
    print(f"Wrote result summary and figures under {result_dir}")


if __name__ == "__main__":
    main()