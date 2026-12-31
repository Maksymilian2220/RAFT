"""Run one RAFT input YAML for one selected validation case.

Change the constants below, then run this file.  The output is one CSV file.
"""

import csv
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import yaml
import matplotlib.pyplot as plt


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent

# ----- Edit these lines only -----
# INPUT_YAML = "OrcaFlex_Validation/VolturnUS-S_OrcaFlex_Striptheory.yaml"
# INPUT_YAML = "OrcaFlex_Validation/VolturnUS-S_OrcaFlex_PotentialTheory.yaml"
INPUT_YAML = "OrcaFlex_Validation/VolturnUS-S_OrcaFlex_PotentialStrip_combined.yaml"
CASE_RANK = 3
WAVE_HEADING = 0.0
GAMMA = 1.0
WIND_SPEED = 0.0
TURBULENCE = 0.0
USE_MOORING = False  # Controls whether mooring loads and restoring forces are enabled in the RAFT model
OUTPUT_CSV = SCRIPT_DIR / "raft_results.csv"
SAVE_SUFFIX = "PotentialStrip_combined"
PLOT_ENABLE = True
PLOT_DIR = SCRIPT_DIR / "plots"

MIN_FREQ = 0.005
MAX_FREQ = 0.50

DOFS = ("surge", "sway", "heave", "roll", "pitch", "yaw")
ROTATIONAL_DOFS = {"roll", "pitch", "yaw"}
VALIDATION_CSV = SCRIPT_DIR / "validation_matrix_7cases.csv"

NACELLE_CHANNELS = {
    "surge": ("nacelle_surge_RA", "nacelle_surge_accel_RA"),
    "sway": ("nacelle_sway_RA", "nacelle_sway_accel_RA"),
    "heave": ("nacelle_heave_RA", "nacelle_heave_accel_RA"),
    "roll": ("nacelle_roll_RA", "nacelle_roll_accel_RA"),
    "pitch": ("nacelle_pitch_RA", "nacelle_pitch_accel_RA"),
    "yaw": ("nacelle_yaw_RA", "nacelle_yaw_accel_RA"),
}

CASE_KEYS = [
    "wind_speed", "wind_heading", "turbulence", "turbine_status",
    "yaw_misalign", "wave_spectrum", "wave_period", "wave_height",
    "wave_heading", "wave_gamma",
]

if not hasattr(np, "trapezoid") and hasattr(np, "trapz"):
    np.trapezoid = np.trapz

sys.path.insert(0, str(REPO_ROOT))
import raft


def read_rank3() -> dict:
    with VALIDATION_CSV.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["rank"] == "3":
                return {
                    "hs": float(row["wave_height_m"]),
                    "tp": float(row["wave_period_s"]),
                    "probability": float(row["probability"]),
                    "case_index": int(row["case_index"]),
                }
    raise ValueError("Rank 3 was not found in validation_matrix_7cases.csv")


def rms(response: np.ndarray) -> float:
    """RAFT standard deviation/RMS: sqrt(0.5 * sum(|response|^2))."""
    values = np.asarray(response, dtype=complex).squeeze()
    return float(np.sqrt(0.5 * np.sum(np.abs(values) ** 2)))


def load_design(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        design = yaml.load(handle, Loader=yaml.FullLoader)
    if not isinstance(design, dict):
        raise ValueError(f"{path} does not contain a YAML mapping")
    return design


def run_model(design_path: Path, hs: float, tp: float, heading: float,
              gamma: float, wind_speed: float, turbulence: float):
    timing = {}

    started = time.perf_counter()
    design = load_design(design_path)
    timing["load_design_s"] = time.perf_counter() - started

    design.setdefault("settings", {})
    design["settings"]["min_freq"] = MIN_FREQ
    design["settings"]["max_freq"] = MAX_FREQ
    design["cases"] = {
        "keys": CASE_KEYS,
        "data": [[
            wind_speed,
            heading,
            turbulence,
            "parked",
            0.0,
            "JONSWAP",
            tp,
            hs,
            heading,
            gamma,
        ]],
    }

    print("Starting RAFT model and analysis...")
    started = time.perf_counter()
    model = raft.Model(design)
    model.analyzeUnloaded()
    timing["analyze_unloaded_s"] = time.perf_counter() - started

    started = time.perf_counter()
    model.analyzeCases(display=0, progress=True)
    timing["analyze_cases_s"] = time.perf_counter() - started
    timing["total_s"] = (
        timing["load_design_s"]
        + timing["analyze_unloaded_s"]
        + timing["analyze_cases_s"]
    )
    return model, timing


def platform_values(model: raft.Model) -> dict:
    """Return platform position, velocity, and acceleration std values."""
    omega = np.asarray(model.results["freq_rad"], dtype=float)
    metrics = model.results["case_metrics"][0][0]
    values = {tier: {} for tier in ("position", "velocity", "acceleration")}

    for dof in DOFS:
        position_ra = np.asarray(metrics[f"{dof}_RA"], dtype=complex)
        position_std = float(np.asarray(metrics[f"{dof}_std"]).squeeze())

        if dof in ROTATIONAL_DOFS:
            position_ra_rad = position_ra * np.pi / 180.0
            velocity_ra_rad_s = 1j * omega * position_ra_rad
            acceleration_ra_rad_s2 = -(omega ** 2) * position_ra_rad
            values["position"][dof] = position_std
            values["velocity"][dof] = np.rad2deg(rms(velocity_ra_rad_s))
            values["acceleration"][dof] = np.rad2deg(rms(acceleration_ra_rad_s2))
        else:
            velocity_ra_m_s = 1j * omega * position_ra
            acceleration_ra_m_s2 = -(omega ** 2) * position_ra
            values["position"][dof] = position_std
            values["velocity"][dof] = rms(velocity_ra_m_s)
            values["acceleration"][dof] = rms(acceleration_ra_m_s2)

    return values


def nacelle_values(model: raft.Model) -> dict:
    """Return nacelle position, velocity, and acceleration std values."""
    omega = np.asarray(model.results["freq_rad"], dtype=float)
    metrics = model.results["case_metrics"][0][0]
    values = {tier: {} for tier in ("position", "velocity", "acceleration")}

    for dof in DOFS:
        motion_channel, acceleration_channel = NACELLE_CHANNELS[dof]
        motion_ra = np.asarray(metrics[motion_channel], dtype=complex)

        if dof in ROTATIONAL_DOFS:
            motion_ra_rad = motion_ra
            velocity_ra_rad_s = 1j * omega * motion_ra_rad
            acceleration_ra_rad_s2 = np.asarray(
                metrics[acceleration_channel], dtype=complex
            )
            values["position"][dof] = np.rad2deg(rms(motion_ra_rad))
            values["velocity"][dof] = np.rad2deg(rms(velocity_ra_rad_s))
            values["acceleration"][dof] = np.rad2deg(rms(acceleration_ra_rad_s2))
        else:
            velocity_ra_m_s = 1j * omega * motion_ra
            acceleration_ra_m_s2 = np.asarray(
                metrics[acceleration_channel], dtype=complex
            )
            values["position"][dof] = rms(motion_ra)
            values["velocity"][dof] = rms(velocity_ra_m_s)
            values["acceleration"][dof] = rms(acceleration_ra_m_s2)

    return values


def unit_for(dof: str, tier: str) -> str:
    if dof in ROTATIONAL_DOFS:
        return {"position": "deg", "velocity": "deg/s", "acceleration": "deg/s^2"}[tier]
    return {"position": "m", "velocity": "m/s", "acceleration": "m/s^2"}[tier]


def write_timing_csv(output_dir: Path, timing_rows: list, rank3: dict,
                     hs: float, tp: float, heading: float, gamma: float,
                     wind_speed: float, turbulence: float) -> None:
    path = output_dir / "run_timing.csv"
    fields = [
        "method", "yaml_file", "status", "rank", "case_index",
        "probability", "hs_m", "tp_s", "wave_heading_deg", "gamma",
        "wind_speed_m_s", "turbulence", "load_design_s",
        "analyze_unloaded_s", "analyze_cases_s", "total_s",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in timing_rows:
            writer.writerow({
                "method": row["method"],
                "yaml_file": str(row["yaml_file"]),
                "status": row["status"],
                "rank": 3,
                "case_index": rank3["case_index"],
                "probability": rank3["probability"],
                "hs_m": hs,
                "tp_s": tp,
                "wave_heading_deg": heading,
                "gamma": gamma,
                "wind_speed_m_s": wind_speed,
                "turbulence": turbulence,
                "load_design_s": row.get("timing", {}).get("load_design_s", ""),
                "analyze_unloaded_s": row.get("timing", {}).get("analyze_unloaded_s", ""),
                "analyze_cases_s": row.get("timing", {}).get("analyze_cases_s", ""),
                "total_s": row.get("timing", {}).get("total_s", ""),
            })


def write_response_csv(output_dir: Path, method_results: dict) -> None:
    platform_path = output_dir / "platform_std_comparison.csv"
    nacelle_path = output_dir / "nacelle_std_comparison.csv"
    summary_path = output_dir / "rank3_comparison_summary.csv"

    fields = ["method", "dof", "response_tier", "standard_deviation", "unit"]
    for path, scope in (
        (platform_path, "platform"),
        (nacelle_path, "nacelle"),
    ):
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for method, result in method_results.items():
                values = result[scope]
                for tier in ("position", "velocity", "acceleration"):
                    for dof in DOFS:
                        writer.writerow({
                            "method": method,
                            "dof": dof,
                            "response_tier": tier,
                            "standard_deviation": values[tier][dof],
                            "unit": unit_for(dof, tier),
                        })

    summary_fields = ["method"]
    for scope in ("platform", "nacelle"):
        scope_label = "platform" if scope == "platform" else "nacelle"
        for tier in ("position", "velocity", "acceleration"):
            for dof in DOFS:
                unit = unit_for(dof, tier)
                summary_fields.append(f"{scope_label}_{dof}_{tier}_{unit.replace('/', '_per_').replace('^', '_')}")

    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields)
        writer.writeheader()
        for method, result in method_results.items():
            row = {"method": method}
            for scope in ("platform", "nacelle"):
                scope_label = scope
                for tier in ("position", "velocity", "acceleration"):
                    for dof in DOFS:
                        unit = unit_for(dof, tier)
                        column = f"{scope_label}_{dof}_{tier}_{unit.replace('/', '_per_').replace('^', '_')}"
                        row[column] = result[scope][tier][dof]
            writer.writerow(row)


def write_frequency_csv(output_dir: Path, method_results: dict) -> None:
    """Export platform displacement RAOs and PSDs for all three methods."""
    path = output_dir / "frequency_response_comparison.csv"
    fields = [
        "method", "frequency_hz", "dof", "displacement_rao",
        "displacement_psd", "rao_unit", "psd_unit",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for method, result in method_results.items():
            model = result["model"]
            omega = np.asarray(model.results["freq_rad"], dtype=float)
            frequency_hz = omega / (2.0 * np.pi)
            metrics = model.results["case_metrics"][0][0]
            fowt = model.fowtList[0]
            wave_amplitude = np.asarray(fowt.zeta[0, :], dtype=complex)
            for dof in DOFS:
                response = np.asarray(metrics[f"{dof}_RA"], dtype=complex)
                response = np.squeeze(response)
                if dof in ROTATIONAL_DOFS:
                    response_rad = response * np.pi / 180.0
                    rao_unit = "rad/m"
                else:
                    response_rad = response
                    rao_unit = "m/m"
                rao = np.zeros_like(response_rad, dtype=complex)
                np.divide(
                    response_rad,
                    wave_amplitude,
                    out=rao,
                    where=np.abs(wave_amplitude) > 0.0,
                )
                psd = np.asarray(metrics[f"{dof}_PSD"], dtype=float).squeeze()
                psd_unit = "deg^2/(rad/s)" if dof in ROTATIONAL_DOFS else "m^2/(rad/s)"
                for index, frequency in enumerate(frequency_hz):
                    writer.writerow({
                        "method": method,
                        "frequency_hz": frequency,
                        "dof": dof,
                        "displacement_rao": abs(rao[index]),
                        "displacement_psd": psd[index],
                        "rao_unit": rao_unit,
                        "psd_unit": psd_unit,
                    })


def write_config_csv(output_dir: Path, rank3: dict, hs: float, tp: float,
                     heading: float, gamma: float, wind_speed: float,
                     turbulence: float) -> None:
    path = output_dir / "rank3_run_config.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["parameter", "value"])
        writer.writerow(["rank", 3])
        writer.writerow(["case_index", rank3["case_index"]])
        writer.writerow(["probability", rank3["probability"]])
        writer.writerow(["hs_m", hs])
        writer.writerow(["tp_s", tp])
        writer.writerow(["wave_heading_deg", heading])
        writer.writerow(["gamma", gamma])
        writer.writerow(["wind_speed_m_s", wind_speed])
        writer.writerow(["turbulence", turbulence])
        writer.writerow(["min_frequency_hz", MIN_FREQ])
        writer.writerow(["max_frequency_hz", MAX_FREQ])
        writer.writerow(["turbine_status", "parked"])



def plot_three_method_comparison(output_dir: Path, method_results: dict) -> None:
    methods = list(method_results)
    colors = ["#4C78A8", "#F58518", "#54A24B"]

    for scope, filename, title in (
        ("platform", "rank3_platform_std_position_velocity_acceleration.png",
         "Rank 3 Platform Response Standard Deviations"),
        ("nacelle", "rank3_nacelle_std_position_velocity_acceleration.png",
         "Rank 3 Nacelle Response Standard Deviations"),
    ):
        figure, axes = plt.subplots(3, 2, figsize=(14, 11), constrained_layout=True)
        for tier_index, tier in enumerate(("position", "velocity", "acceleration")):
            row_axes = axes[tier_index]
            for column, rotational in enumerate((False, True)):
                axis = row_axes[column]
                selected = [dof for dof in DOFS if (dof in ROTATIONAL_DOFS) == rotational]
                positions = np.arange(len(selected))
                width = 0.24
                for method_index, method in enumerate(methods):
                    values = [method_results[method][scope][tier][dof] for dof in selected]
                    axis.bar(
                        positions + (method_index - 1) * width,
                        values,
                        width,
                        label=method,
                        color=colors[method_index],
                    )
                axis.set_xticks(positions, [dof.capitalize() for dof in selected])
                axis.set_title(f"{tier.capitalize()} - {'Rotational' if rotational else 'Translation'}")
                axis.grid(True, axis="y", alpha=0.25)
                axis.spines[["top", "right"]].set_visible(False)
                if selected:
                    units = sorted({unit_for(dof, tier) for dof in selected})
                    axis.set_ylabel("Standard deviation [" + ", ".join(units) + "]")
                if tier_index == 0:
                    axis.legend(fontsize=8)
        figure.suptitle(title)
        figure.savefig(output_dir / filename, dpi=200)
        plt.close(figure)


def read_selected_case() -> dict:
    with VALIDATION_CSV.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if int(row["rank"]) == CASE_RANK:
                return {
                    "hs": float(row["wave_height_m"]),
                    "tp": float(row["wave_period_s"]),
                    "probability": float(row["probability"]),
                    "case_index": int(row["case_index"])
                    if row["case_index"] else None,
                    "rank": int(row["rank"]),
                }
    raise ValueError(f"Rank {CASE_RANK} was not found")


def write_psd_csv(output_path: Path, model: raft.Model) -> None:
    omega = np.asarray(model.results["freq_rad"], dtype=float)
    frequency = omega / (2.0 * np.pi)
    if len(frequency) < 2 or not np.allclose(
        np.diff(frequency), frequency[1] - frequency[0]
    ):
        raise ValueError("PSD export requires an evenly spaced frequency grid")
    frequency_step = frequency[1] - frequency[0]
    if frequency_step <= 0:
        raise ValueError("PSD export requires increasing frequencies")
    metrics = model.results["case_metrics"][0][0]
    fields = ["frequency_hz", "location", "dof", "response", "psd", "unit"]
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for location in ("platform", "nacelle"):
            for dof in DOFS:
                key = (f"{dof}_RA" if location == "platform"
                       else NACELLE_CHANNELS[dof][0])
                amplitude = np.asarray(metrics[key], dtype=complex).reshape(
                    -1, len(omega)
                )
                if location == "nacelle" and dof in ROTATIONAL_DOFS:
                    amplitude = amplitude * (180.0 / np.pi)
                displacement_psd = (
                    np.sum(0.5 * np.abs(amplitude) ** 2, axis=0)
                    / frequency_step
                )
                for response, factor in (
                    ("position", 1), ("velocity", omega ** 2),
                    ("acceleration", omega ** 4),
                ):
                    psd = displacement_psd * factor
                    for freq, value in zip(frequency, psd):
                        writer.writerow({
                            "frequency_hz": freq, "location": location,
                            "dof": dof,
                            "response": response, "psd": value,
                            "unit": f"({unit_for(dof, response)})^2/Hz",
                        })


def write_one_case_csv(output_path: Path, model: raft.Model,
                       timing: dict, case: dict) -> None:
    omega = np.asarray(model.results["freq_rad"], dtype=float)
    metrics = model.results["case_metrics"][0][0]
    platform = {tier: {} for tier in
                ("position", "velocity", "acceleration")}
    nacelle = {tier: {} for tier in
               ("position", "velocity", "acceleration")}

    for dof in DOFS:
        position_ra = np.asarray(metrics[f"{dof}_RA"], dtype=complex)
        position_std = float(np.asarray(metrics[f"{dof}_std"]).squeeze())

        if dof in ROTATIONAL_DOFS:
            position_ra_rad = position_ra * np.pi / 180.0
            platform["position"][dof] = position_std
            platform["velocity"][dof] = np.rad2deg(
                rms(1j * omega * position_ra_rad)
            )
            platform["acceleration"][dof] = np.rad2deg(
                rms(-(omega ** 2) * position_ra_rad)
            )
        else:
            platform["position"][dof] = position_std
            platform["velocity"][dof] = rms(1j * omega * position_ra)
            platform["acceleration"][dof] = rms(
                -(omega ** 2) * position_ra
            )

        motion_channel, acceleration_channel = NACELLE_CHANNELS[dof]
        motion_ra = np.asarray(metrics[motion_channel], dtype=complex)
        acceleration_ra = np.asarray(
            metrics[acceleration_channel], dtype=complex
        )
        if dof in ROTATIONAL_DOFS:
            nacelle["position"][dof] = np.rad2deg(rms(motion_ra))
            nacelle["velocity"][dof] = np.rad2deg(
                rms(1j * omega * motion_ra)
            )
            nacelle["acceleration"][dof] = np.rad2deg(
                rms(acceleration_ra)
            )
        else:
            nacelle["position"][dof] = rms(motion_ra)
            nacelle["velocity"][dof] = rms(
                1j * omega * motion_ra
            )
            nacelle["acceleration"][dof] = rms(acceleration_ra)

    fields = [
        "rank", "case_index", "probability", "hs_m", "tp_s",
        "wave_heading_deg", "gamma", "wind_speed_m_s", "turbulence",
        "input_yaml", "load_design_s", "analyze_unloaded_s",
        "analyze_cases_s", "total_s", "location", "dof", "response",
        "standard_deviation", "unit", "mean",
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for location, tiers in (
            ("platform", platform),
            ("nacelle", nacelle),
        ):
            for response, values in tiers.items():
                for dof in DOFS:
                    if dof in ROTATIONAL_DOFS:
                        unit = {
                            "position": "deg",
                            "velocity": "deg/s",
                            "acceleration": "deg/s^2",
                        }[response]
                    else:
                        unit = {
                            "position": "m",
                            "velocity": "m/s",
                            "acceleration": "m/s^2",
                        }[response]
                    writer.writerow({
                        "rank": case["rank"],
                        "case_index": case["case_index"],
                        "probability": case["probability"],
                        "hs_m": case["hs"],
                        "tp_s": case["tp"],
                        "wave_heading_deg": WAVE_HEADING,
                        "gamma": GAMMA,
                        "wind_speed_m_s": WIND_SPEED,
                        "turbulence": TURBULENCE,
                        "input_yaml": str(INPUT_YAML),
                        "load_design_s": timing["load_design_s"],
                        "analyze_unloaded_s": timing["analyze_unloaded_s"],
                        "analyze_cases_s": timing["analyze_cases_s"],
                        "total_s": timing["total_s"],
                        "location": location,
                        "dof": dof,
                        "response": response,
                        "standard_deviation": values[dof],
                        "unit": unit,
                        "mean": (
                            float(np.asarray(metrics[f"{dof}_avg"]).squeeze())
                            if (location == "platform" and response == "position"
                                and dof in ROTATIONAL_DOFS) else ""
                        ),
                    })


def plot_results(model: raft.Model) -> None:
    if not PLOT_ENABLE:
        return

    platform = platform_values(model)
    nacelle = nacelle_values(model)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    for location, values_by_tier in (
        ("platform", platform),
        ("nacelle", nacelle),
    ):
        figure, axes = plt.subplots(3, 2, figsize=(14, 11),
                                    constrained_layout=True)
        for row, response in enumerate(
                ("position", "velocity", "acceleration")
        ):
            for column, is_rotational in enumerate((False, True)):
                channels = (("roll", "pitch", "yaw") if is_rotational
                            else ("surge", "sway", "heave"))
                axis = axes[row, column]
                values = [values_by_tier[response][dof]
                          for dof in channels]
                positions = np.arange(len(channels))
                axis.bar(positions, values, color="#4C78A8")
                axis.set_xticks(positions,
                               [dof.capitalize() for dof in channels])
                channel_type = "Rotational" if is_rotational else "Translation"
                axis.set_title(f"{response.capitalize()} - {channel_type}")
                units = sorted({unit_for(dof, response)
                                for dof in channels})
                axis.set_ylabel(
                    "Standard deviation [" + ", ".join(units) + "]"
                )
                axis.grid(axis="y", alpha=0.25)
                axis.spines[["top", "right"]].set_visible(False)

        figure.suptitle(
            f"{location.capitalize()} response standard deviations"
        )
        output_path = suffixed_path(
            PLOT_DIR / f"{location}_response_std.png"
        )
        figure.savefig(output_path, dpi=200)
        plt.close(figure)
        print(f"Saved plot: {output_path}")


def suffixed_path(path: Path) -> Path:
    """Add SAVE_SUFFIX before a file's extension."""
    suffix = SAVE_SUFFIX.strip().strip(" _")
    if not suffix:
        return path
    return path.with_name(f"{path.stem}_{suffix}{path.suffix}")


def main() -> None:
    case = read_selected_case()
    yaml_path = Path(INPUT_YAML).expanduser()
    if not yaml_path.is_absolute():
        yaml_path = (REPO_ROOT / yaml_path).resolve()
    if not yaml_path.is_file():
        raise FileNotFoundError(f"RAFT YAML not found: {yaml_path}")

    print(f"Hs={case['hs']:g} m, Tp={case['tp']:g} s")
    print(f"YAML: {yaml_path}")

    design = load_design(yaml_path)
    if USE_MOORING:
        print("Mooring: enabled")
    else:
        design.pop("mooring", None)
        print("Mooring: disabled")

    design.setdefault("settings", {})
    design["settings"]["min_freq"] = MIN_FREQ
    design["settings"]["max_freq"] = MAX_FREQ
    design["cases"] = {
        "keys": CASE_KEYS,
        "data": [[WIND_SPEED, WAVE_HEADING, TURBULENCE, "parked",
                   0.0, "JONSWAP", case["tp"], case["hs"],
                   WAVE_HEADING, GAMMA]],
    }

    shutil.copy2(
        yaml_path,
        suffixed_path(SCRIPT_DIR / "input_used.yaml"),
    )
    print("Starting RAFT model and analysis...")

    started = time.perf_counter()
    model = raft.Model(design)
    model.analyzeUnloaded()
    analyze_unloaded_s = time.perf_counter() - started

    started = time.perf_counter()
    model.analyzeCases(display=0, progress=True)
    analyze_cases_s = time.perf_counter() - started

    timing = {
        "load_design_s": 0.0,
        "analyze_unloaded_s": analyze_unloaded_s,
        "analyze_cases_s": analyze_cases_s,
        "total_s": analyze_unloaded_s + analyze_cases_s,
    }

    result_csv = suffixed_path(OUTPUT_CSV)
    write_one_case_csv(result_csv, model, timing, case)
    print(f"Saved RAFT results to {result_csv}")
    psd_csv = result_csv.with_name(f"{result_csv.stem}_psd.csv")
    write_psd_csv(psd_csv, model)
    print(f"Saved RAFT PSDs to {psd_csv}")
    plot_results(model)


if __name__ == "__main__":
    main()
