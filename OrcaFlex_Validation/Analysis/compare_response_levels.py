"""Compare OrcaFlex motion and kinematic response levels with RAFT spectra."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import welch

try:
    from . import compare_case_folders as batch
    from . import compare_regular_wave as regular
except ImportError:
    import compare_case_folders as batch
    import compare_regular_wave as regular

matplotlib.use("Agg")

DOFS = regular.DOFS
QUANTITIES = ("displacement", "velocity", "acceleration")


def band_limited_std(time, signal, lower_hz, upper_hz):
    sample_rate = 1.0 / float(np.median(np.diff(time)))
    frequencies, density = welch(signal, fs=sample_rate, window="hann",
                                 nperseg=len(time), detrend="constant")
    lower = max(lower_hz, frequencies[0])
    upper = min(upper_hz, frequencies[-1])
    if lower >= upper:
        return None
    inner = frequencies[(frequencies > lower) & (frequencies < upper)]
    points = np.concatenate(([lower], inner, [upper]))
    return float(np.sqrt(max(np.trapezoid(np.interp(points, frequencies, density), points), 0.0)))


def raft_spectral_std(frequencies, density, upper_hz):
    frequencies = np.asarray(frequencies, dtype=float)
    density = np.asarray(density, dtype=float)
    if len(frequencies) < 2:
        return None
    step = float(np.median(np.diff(frequencies)))
    mask = frequencies <= upper_hz + step * 1e-6
    return float(np.sqrt(max(np.sum(density[mask]) * step * 2.0 * np.pi, 0.0)))


def load_raft(folder):
    response = {dof: {"frequency": [], **{quantity: [] for quantity in QUANTITIES}}
                for dof in DOFS}
    with (folder / "full_frequency_response.csv").open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            data = response[row["dof"]]
            data["frequency"].append(float(row["frequency_hz"]))
            for quantity in QUANTITIES:
                data[quantity].append(float(row[f"{quantity}_psd"]))
    with (folder / "selected_response.csv").open(newline="", encoding="utf-8-sig") as stream:
        selected = {row["dof"]: row for row in csv.DictReader(stream)}
    return response, selected


def channel_specs(channels):
    specs = []
    for channel_set, names in regular.CHANNEL_SETS.items():
        for dof, name in zip(DOFS, names):
            if name in channels:
                specs.append(("displacement", channel_set, dof, name, 1.0))
    for quantity in ("velocity", "acceleration"):
        for index, dof in enumerate(DOFS):
            axis = ("x", "y", "z")[index % 3]
            if index < 3:
                name = f"G{axis.upper()} {quantity}"
                frame = "global translation"
                factor = 1.0
            else:
                name = f"{axis} angular {quantity}"
                frame = "body angular"
                factor = 180.0 / np.pi
            if name in channels:
                specs.append((quantity, frame, dof, name, factor))
    return specs


def unit_for(quantity, dof):
    base = "m" if dof in DOFS[:3] else "deg"
    return base + {"displacement": "", "velocity": "/s", "acceleration": "/s^2"}[quantity]


def compare_case(case, response, selected):
    rows = []
    first_histories = {}
    repeated = []
    settings = case["settings"]
    is_regular = settings["spectrum"] == "regular"
    frequency = 1.0 / settings["wave_period_s"]
    for seed, exports in case["seeds"].items():
        for family, path in exports.items():
            time, channels = regular.read_orcaflex_export(path)
            if "Dynamic x" in channels:
                previous = first_histories.get(family)
                if previous is None:
                    first_histories[family] = (
                        seed, time, channels["Dynamic x"])
                elif (time.shape == previous[1].shape and np.allclose(time, previous[1], rtol=0, atol=1e-9)
                      and np.allclose(channels["Dynamic x"], previous[2], rtol=1e-8, atol=1e-8)):
                    repeated.append(
                        f"{case['case_id']} / {family}: seed {seed} matches seed {previous[0]} in Dynamic x")
            nyquist = 0.5 / float(np.median(np.diff(time)))
            for quantity, channel_set, dof, channel, factor in channel_specs(channels):
                signal = channels[channel] * factor
                data = response[dof]
                lower = data["frequency"][0]
                upper = min(data["frequency"][-1], nyquist)
                if is_regular:
                    observed = regular.fit_harmonic(
                        time, signal, frequency)["amplitude"]
                    selected_row = selected[dof]
                    selected_frequency = float(
                        selected_row["selected_frequency_hz"])
                    spacing = np.median(np.diff(data["frequency"]))
                    wave = (regular.fit_harmonic(time, channels["Sea surface Z"], frequency)["amplitude"]
                            if "Sea surface Z" in channels else settings["wave_height_m"] / 2.0)
                    raft_wave = float(selected_row["wave_amplitude_m"])
                    reference = (float(selected_row[f"{quantity}_amplitude"]) * wave / raft_wave
                                 if raft_wave > 0 and abs(selected_frequency - frequency) <= spacing * 0.51
                                 else None)
                    metric = "harmonic amplitude"
                else:
                    observed = band_limited_std(time, signal, lower, upper)
                    reference = raft_spectral_std(
                        data["frequency"], data[quantity], upper)
                    metric = "band-limited standard deviation"
                rows.append({
                    "case_id": case["case_id"], "seed": seed, "family": family,
                    "source_file": str(path), "quantity": quantity, "channel_set": channel_set,
                    "channel": channel, "dof": dof, "unit": unit_for(quantity, dof),
                    "metric": metric, "frequency_min_hz": lower, "frequency_max_hz": upper,
                    "peak_inside_band": frequency <= upper,
                    "orcaflex": observed, "raft": reference,
                })
    return rows, repeated


def summarize(rows):
    groups = {}
    keys = ("case_id", "family", "quantity", "channel_set",
            "channel", "dof", "unit", "metric")
    for row in rows:
        groups.setdefault(tuple(row[key] for key in keys), []).append(row)
    output = []
    for key, group in groups.items():
        observed = np.asarray([row["orcaflex"]
                              for row in group if row["orcaflex"] is not None])
        reference = np.asarray([row["raft"]
                               for row in group if row["raft"] is not None])
        mean = float(np.mean(observed)) if len(observed) else None
        raft = float(np.mean(reference)) if len(reference) else None
        output.append({**dict(zip(keys, key)), "seeds": len(observed),
                       "orcaflex_mean": mean,
                       "orcaflex_seed_sd": float(np.std(observed, ddof=1)) if len(observed) > 1 else 0.0,
                       "raft": raft, "difference_orcaflex_minus_raft": mean - raft if mean is not None and raft is not None else None,
                       "difference_percent_of_raft": 100 * (mean - raft) / raft if mean is not None and raft is not None and abs(raft) > 1e-8 else None,
                       "frequency_min_hz": max(row["frequency_min_hz"] for row in group),
                       "frequency_max_hz": min(row["frequency_max_hz"] for row in group),
                       "peak_inside_band": all(row["peak_inside_band"] for row in group)})
    return output


def comparable_platform_rows(rows):
    """Keep platform-to-platform metrics with matching response channels."""
    return [
        row for row in rows
        if row["family"] == "VolTurnUS"
        and (
            row["quantity"] != "displacement"
            or row["channel_set"] == "Primary WF"
        )
    ]


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_case(path, case_id, family, rows):
    figure, axes = plt.subplots(
        3, 2, figsize=(13, 11), constrained_layout=True)
    for row_index, quantity in enumerate(QUANTITIES):
        for column_index in range(2):
            axis = axes[row_index, column_index]
            dofs = DOFS[column_index * 3:column_index * 3 + 3]
            candidates = [item for item in rows if item["quantity"]
                          == quantity and item["dof"] in dofs]
            channel_sets = sorted({item["channel_set"] for item in candidates})
            positions = np.arange(3)
            width = 0.8 / max(len(channel_sets) + 1, 1)
            for index, channel_set in enumerate(channel_sets):
                values = [next((item["orcaflex_mean"] for item in candidates if item["dof"]
                               == dof and item["channel_set"] == channel_set), np.nan) for dof in dofs]
                errors = [next((item["orcaflex_seed_sd"] for item in candidates if item["dof"]
                               == dof and item["channel_set"] == channel_set), 0.0) for dof in dofs]
                axis.bar(positions - 0.4 + width * (index + 0.5), values, width, yerr=errors, capsize=2,
                         color=("tab:blue", "tab:orange")[index % 2], label=f"OrcaFlex {channel_set}")
            references = [next((item["raft"] for item in candidates if item["dof"]
                               == dof and item["raft"] is not None), np.nan) for dof in dofs]
            axis.bar(positions - 0.4 + width * (len(channel_sets) + 0.5),
                     references, width, color="tab:green", label="RAFT")
            axis.set_xticks(positions, [dof.capitalize() for dof in dofs])
            axis.set_ylabel(
                f"{quantity.capitalize()} [{unit_for(quantity, dofs[0])}]")
            axis.grid(axis="y", alpha=0.25)
            axis.set_axisbelow(True)
            axis.legend(fontsize=7)
    metric = rows[0]["metric"]
    figure.suptitle(
        f"{case_id} | {family}\n{metric}; preliminary, frames and inputs unverified", fontsize=11)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def run(results, output):
    manifest = json.loads(
        (results / "run_manifest.json").read_text(encoding="utf-8"))
    rows = []
    warnings = []
    repeated = []
    output.mkdir(parents=True, exist_ok=True)
    for recorded in manifest["cases"]:
        case_root = Path(recorded["folder"])
        cases = batch.discover_cases(
            case_root,
            manifest["max_seeds_per_condition"],
            manifest["default_wind_speed_m_s"],
        )
        case = next(
            item for item in cases if item["case_id"] == recorded["case_id"]
        )
        expected_hashes = sorted(item["sha256"] for item in recorded["inputs"])
        actual_hashes = sorted(
            batch._sha256(path)
            for exports in case["seeds"].values()
            for path in exports.values()
        )
        if actual_hashes != expected_hashes:
            raise ValueError(
                f"Input files differ from the RAFT manifest for {case['case_id']}; rerun the batch comparison.")
        folder = results / "raft" / case["case_id"]
        response, selected = load_raft(folder)
        case_rows, case_repeated = compare_case(case, response, selected)
        case_rows = comparable_platform_rows(case_rows)
        rows.extend(case_rows)
        repeated.extend(
            item for item in case_repeated if " / VolTurnUS:" in item
        )
        maximum = response["surge"]["frequency"][-1]
        peak = 1.0 / case["settings"]["wave_period_s"]
        warnings.append((case["case_id"], maximum, peak,
                        case["settings"]["spectrum_label_conflict"]))
    summary = summarize(rows)
    write_csv(output / "per_seed_levels.csv", rows)
    write_csv(output / "comparison_levels.csv", summary)
    figures = []
    for case_id, family in sorted({(row["case_id"], row["family"]) for row in summary}):
        selected_rows = [row for row in summary if row["case_id"]
                         == case_id and row["family"] == family]
        filename = f"{case_id}__{family}.png"
        plot_case(output / filename, case_id, family, selected_rows)
        figures.append(filename)
    lines = ["# Preliminary OrcaFlex / RAFT response comparison", "",
             f"Compared {len(manifest['cases'])} conditions, {len(figures)} case/export combinations, and {len(rows)} seed/channel levels.", "",
             "Irregular cases compare Welch spectral standard deviation integrated over the common RAFT/OrcaFlex frequency band. Regular cases compare fitted harmonic amplitudes at 1/Tp against a RAFT JONSWAP component scaled by measured wave amplitude (or nominal H/2 when unavailable). Error bars are the sample standard deviation across seeds; single-seed error bars are zero, not uncertainty estimates.", "",
             "Only the VolTurnUS platform export is compared with RAFT platform DOFs. Displacement uses OrcaFlex Primary WF channels; translational velocity and acceleration use global components, and angular rates and accelerations use body-axis components converted from radians to degrees. No point transformation is applied. Verify frames, axes, wave heading, and filtering before interpreting differences.", "",
             "RAFT is a parked-turbine frequency-domain reference with zero wind for this case; OrcaFlex random seeds are not reproduced. Run-specific wave settings and transient treatment remain unverified. Mooring added-mass and drag coefficients are aligned in the RAFT runner, but OrcaFlex separates structural OD from hydrodynamic drag diameter while RAFT uses one diameter field, so the models are not fully equivalent.", "",
             "Existing RAFT spectra are frequency-limited. Acceleration is especially sensitive to the missing high-frequency response, so band-limited levels are not total acceleration. The frequency cutoff has not been convergence-tested. Percentage differences are omitted when the RAFT value is at most 1e-8 in the displayed units.", "",
             "| Condition | RAFT max frequency [Hz] | Wave peak [Hz] | Peak in band | Conflicting spectrum labels |",
             "|---|---:|---:|---|---|"]
    for case_id, maximum, peak, conflict in warnings:
        lines.append(
            f"| {case_id} | {maximum:.4f} | {peak:.4f} | {'yes' if peak <= maximum else 'NO'} | {'yes' if conflict else 'no'} |")
    lines.extend(["", "A wave peak outside the RAFT band means the comparison excludes the peak; conflicting spectrum labels require checking the original simulation setup.", "", "## Representative Platform Levels", "",
                 "Platform-only levels: Primary WF displacement and platform global translational/body angular acceleration. Differences are OrcaFlex minus RAFT, relative to RAFT. All values are preliminary.", "", "| Condition | Export | Quantity | DOF | Unit | OrcaFlex mean | RAFT | Difference [%] |", "|---|---|---|---|---|---:|---:|---:|"])
    for case_id in sorted({row["case_id"] for row in summary}):
        family = "VolTurnUS"
        for quantity in ("displacement", "acceleration"):
            for dof in ("surge", "heave", "pitch"):
                matching = [row for row in summary if row["case_id"] == case_id and row["family"] == family
                            and row["quantity"] == quantity and row["dof"] == dof
                            and (quantity != "displacement" or row["channel_set"] == "Primary WF")]
                if not matching:
                    continue
                row = matching[0]
                observed = f"{row['orcaflex_mean']:.4g}" if row["orcaflex_mean"] is not None else "n/a"
                reference = f"{row['raft']:.4g}" if row["raft"] is not None else "n/a"
                difference = f"{row['difference_percent_of_raft']:.1f}" if row["difference_percent_of_raft"] is not None else "n/a"
                lines.append(
                    f"| {case_id} | {family} | {quantity} | {dof} | {row['unit']} | {observed} | {reference} | {difference} |")
    lines.extend(["", "## Repeated Histories", "", "The following seed-labeled files have effectively identical Dynamic x time histories (absolute and relative tolerances 1e-8). This does not establish that other channels are identical, but the seeds must not be assumed independent without checking the source simulations.", ""])
    lines.extend(f"- {item}" for item in repeated)
    if not repeated:
        lines.append(
            "No repeated Dynamic x histories detected at these tolerances.")
    lines.extend(["", "## Outputs", "", "- `comparison_levels.csv`: case/quantity/DOF means, seed spread, RAFT values and differences.",
                 "- `per_seed_levels.csv`: individual source channels and results.", "- Figures: one per condition and export family.", ""])
    (output / "README.md").write_text("\n".join(lines), encoding="utf-8")
    print(
        f"Compared {len(manifest['cases'])} conditions: {len(rows)} seed/channel levels, {len(figures)} figures in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=batch.DEFAULT_OUTPUT)
    parser.add_argument("--output", type=Path,
                        default=batch.DEFAULT_OUTPUT / "response_levels")
    args = parser.parse_args()
    run(args.results.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
