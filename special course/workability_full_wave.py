"""Run RAFT workability cases across wave headings for 2006-2025 ERA5."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import raft
import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = Path(__file__).resolve().parent / "results"
YAML = REPO_ROOT / "designs" / "VolturnUS-S.yaml"
WAVE_DISTRIBUTION = (
    REPO_ROOT / "Pre_Processing" / "wave_results_2006_2025"
    / "raft_event_raster.csv"
)
OUTPUT_DIR = RESULTS_DIR / "workability_2006_2025"

# Workability limits and analysis settings.
GRAVITY_M_S2 = 9.81
HOURS_PER_YEAR = 8760.0
# Transit Passenger screening limits; horizontal values combine x/y RMS.
NACELLE_HORIZONTAL_LIMIT_M_S2 = 0.04 #* GRAVITY_M_S2
NACELLE_VERTICAL_LIMIT_M_S2 = 0.05 #* GRAVITY_M_S2
# User-selected screening limit over the ISO 6897 low-frequency band; this is
# a single acceleration threshold, not the standard's frequency-dependent curve.
PLATFORM_LOW_FREQUENCY_LIMIT_M_S2 = 0.04 * GRAVITY_M_S2
PLATFORM_LOW_FREQUENCY_BAND_HZ = (0.063, 1.0)
BOAT_LANDING_HORIZONTAL_LIMIT_M_S2 = 0.04 * GRAVITY_M_S2
BOAT_LANDING_VERTICAL_LIMIT_M_S2 = 0.05 * GRAVITY_M_S2
# Provisional floater-origin point, in global x/y/z metres relative to RAFT's
# platform reference point. Replace with the actual boat-landing coordinates.
# This evaluates platform-side acceleration only; no CTV/vessel motion is modeled.
BOAT_LANDING_POINT_M = (0.0, 0.0, 0.0)

STEADY_WIND_SPEED_M_S = 10.0
STEADY_WIND_HEADING_DEG = 0.0
STEADY_TURBULENCE = 0.0
WAVE_HEADINGS_DEG = (0.0, 15.0, 30.0, 45.0, 60.0)
MAX_PLOTS_PER_GROUP_AND_DOF = 5

CASE_KEYS = [
    "wind_speed",
    "wind_heading",
    "turbulence",
    "turbine_status",
    "yaw_misalign",
    "wave_spectrum",
    "wave_period",
    "wave_height",
    "wave_heading",
]
DOFS = ("surge", "sway", "heave", "roll", "pitch", "yaw")
TRANSLATIONAL_DOFS = ("surge", "sway", "heave")
DOF_UNITS = {
    "surge": "m/s^2",
    "sway": "m/s^2",
    "heave": "m/s^2",
    "roll": "rad/s^2",
    "pitch": "rad/s^2",
    "yaw": "rad/s^2",
}


def load_design(path=YAML):
    with Path(path).open(encoding="utf-8") as handle:
        design = yaml.load(handle, Loader=yaml.FullLoader)
    if not isinstance(design, dict):
        raise ValueError(f"{path} does not contain a YAML mapping")
    return design


def run(design, display=0):
    model = raft.Model(design)
    model.analyzeUnloaded()
    model.analyzeCases(display=display)
    return model


def event_raster_to_cases(csv_path=WAVE_DISTRIBUTION):
    """Load existing retained wave bins and their all-record probabilities."""
    csv_path = Path(csv_path)
    required = {
        "hs_center_m",
        "tp_center_s",
        "retained_count",
        "retained_probability_of_all",
    }
    cases, probabilities, counts = [], [], []
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not required <= set(reader.fieldnames):
            raise ValueError(
                f"{csv_path} must contain columns {sorted(required)}"
            )
        for line_number, row in enumerate(reader, start=2):
            try:
                height = float(row["hs_center_m"])
                period = float(row["tp_center_s"])
                count = int(row["retained_count"])
                probability = float(row["retained_probability_of_all"])
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid sea-state values at {csv_path}:{line_number}"
                ) from error
            if (
                not np.isfinite(height) or height < 0.0
                or not np.isfinite(period) or period <= 0.0
                or count <= 0
                or not np.isfinite(probability) or probability <= 0.0
            ):
                raise ValueError(
                    f"Invalid sea-state values at {csv_path}:{line_number}"
                )
            cases.append([
                STEADY_WIND_SPEED_M_S,
                STEADY_WIND_HEADING_DEG,
                STEADY_TURBULENCE,
                "parked",
                0.0,
                "JONSWAP",
                period,
                height,
                WAVE_HEADINGS_DEG[0],
            ])
            counts.append(count)
            probabilities.append(probability)

    if not cases:
        raise ValueError(f"No sea-state bins found in {csv_path}")

    metadata_path = csv_path.with_name("metadata.json")
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Preprocessing metadata is required to preserve the probability "
            f"denominator: {metadata_path}"
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    try:
        total_observations = int(metadata["expected_hourly_observations"])
        valid_observations = int(metadata["valid_paired_observations"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            f"Missing hourly observation counts in {metadata_path}"
        ) from error
    counts = np.asarray(counts, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    if total_observations <= 0 or valid_observations <= 0:
        raise ValueError(f"Invalid observation counts in {metadata_path}")
    expected_probability = counts.sum() / valid_observations
    if not np.isclose(probabilities.sum(), expected_probability, atol=1e-8):
        raise ValueError(
            f"Probabilities in {csv_path} do not match retained counts and "
            f"the valid-hour denominator in {metadata_path}"
        )

    print(
        f"Loaded {len(cases)} pre-binned sea states from {csv_path}; "
        f"{int(counts.sum())}/{valid_observations} valid hours are represented. "
        "Using retained_probability_of_all; probabilities are not "
        "renormalized."
    )
    return cases, probabilities, counts, valid_observations, total_observations


def _one_rotor_rms(metrics, name):
    values = np.asarray(metrics[name], dtype=float).reshape(-1)
    if values.size == 0:
        raise ValueError(f"RAFT returned no rotor values for {name}")
    return float(values[0])


def _response_array(metrics, dof):
    values = np.asarray(metrics[f"{dof}_RA"], dtype=complex)
    if values.ndim == 1:
        values = values[np.newaxis, :]
    if values.ndim != 2:
        raise ValueError(
            f"RAFT {dof}_RA must have source and frequency axes; "
            f"got shape {values.shape}"
        )
    return values


def _response_psd_per_rad(metrics, dof, dw):
    response = _response_array(metrics, dof)
    if dof in ("roll", "pitch", "yaw"):
        response = response * (np.pi / 180.0)
    return 0.5 * np.sum(np.abs(response) ** 2, axis=0) / dw


def _landing_point_acceleration_psds(metrics, point_m, dw):
    """Return x/y/z acceleration PSDs at a point relative to the platform PRP."""
    point = np.asarray(point_m, dtype=float)
    if point.shape != (3,) or not np.all(np.isfinite(point)):
        raise ValueError("BOAT_LANDING_POINT_M must be three finite coordinates")

    translation = np.stack(
        [_response_array(metrics, dof) for dof in TRANSLATIONAL_DOFS],
        axis=-1,
    )
    rotation = np.stack(
        [
            _response_array(metrics, dof) * (np.pi / 180.0)
            for dof in ("roll", "pitch", "yaw")
        ],
        axis=-1,
    )
    if translation.shape != rotation.shape:
        raise ValueError(
            "RAFT translation and rotation response shapes do not match: "
            f"{translation.shape} != {rotation.shape}"
        )

    point_displacement = translation + np.cross(rotation, point)
    displacement_psd = (
        0.5 * np.sum(np.abs(point_displacement) ** 2, axis=0) / dw
    )
    return displacement_psd


def _integrated_acceleration_rms(
        displacement_psd_per_rad, frequencies_rad, dw, frequency_mask=None):
    acceleration_psd = displacement_psd_per_rad * frequencies_rad**4
    if frequency_mask is not None:
        acceleration_psd = acceleration_psd[frequency_mask]
    return float(np.sqrt(np.sum(acceleration_psd) * dw))


def _case_response(model, case_metrics, case, case_index, probability):
    frequencies_rad = np.asarray(model.results["freq_rad"], dtype=float)
    frequencies_hz = frequencies_rad / (2.0 * np.pi)
    fowt = model.fowtList[0]
    dw = float(fowt.dw)
    if frequencies_rad.ndim != 1 or frequencies_rad.size == 0 or dw <= 0.0:
        raise ValueError("RAFT returned invalid frequencies or frequency spacing")

    displacement_psd = {
        dof: _response_psd_per_rad(case_metrics, dof, dw)
        for dof in DOFS
    }
    if any(values.size != frequencies_rad.size
           for values in displacement_psd.values()):
        raise ValueError("RAFT response PSD lengths do not match its frequencies")
    acceleration_psd = {
        dof: values * frequencies_rad**4
        for dof, values in displacement_psd.items()
    }
    acceleration_rms = {
        dof: _integrated_acceleration_rms(
            displacement_psd[dof], frequencies_rad, dw
        )
        for dof in DOFS
    }

    low_hz, high_hz = PLATFORM_LOW_FREQUENCY_BAND_HZ
    low_frequency_mask = (frequencies_hz >= low_hz) & (frequencies_hz <= high_hz)
    if not np.any(low_frequency_mask):
        raise ValueError(
            "RAFT frequency grid does not cover platform low-frequency band "
            f"{PLATFORM_LOW_FREQUENCY_BAND_HZ}"
        )
    low_surge_rms = _integrated_acceleration_rms(
        displacement_psd["surge"], frequencies_rad, dw, low_frequency_mask
    )
    low_sway_rms = _integrated_acceleration_rms(
        displacement_psd["sway"], frequencies_rad, dw, low_frequency_mask
    )

    landing_displacement_psd = _landing_point_acceleration_psds(
        case_metrics, BOAT_LANDING_POINT_M, dw
    )
    landing_acceleration_psd = (
        landing_displacement_psd * frequencies_rad[:, np.newaxis]**4
    )
    landing_acceleration_rms = np.sqrt(
        np.sum(landing_acceleration_psd, axis=0) * dw
    )

    nacelle_horizontal_rms = float(np.hypot(
        _one_rotor_rms(case_metrics, "AxRNA_std"),
        _one_rotor_rms(case_metrics, "AyRNA_std"),
    ))
    nacelle_vertical_rms = _one_rotor_rms(case_metrics, "AzRNA_std")
    platform_horizontal_low_frequency_rms = float(
        np.hypot(low_surge_rms, low_sway_rms)
    )
    boat_landing_horizontal_rms = float(
        np.hypot(landing_acceleration_rms[0], landing_acceleration_rms[1])
    )
    boat_landing_vertical_rms = float(landing_acceleration_rms[2])

    ratios = {
        "nacelle_horizontal": (
            nacelle_horizontal_rms / NACELLE_HORIZONTAL_LIMIT_M_S2
        ),
        "nacelle_vertical": (
            nacelle_vertical_rms / NACELLE_VERTICAL_LIMIT_M_S2
        ),
        "platform_low_frequency_horizontal": (
            platform_horizontal_low_frequency_rms
            / PLATFORM_LOW_FREQUENCY_LIMIT_M_S2
        ),
        "boat_landing_horizontal": (
            boat_landing_horizontal_rms
            / BOAT_LANDING_HORIZONTAL_LIMIT_M_S2
        ),
        "boat_landing_vertical": (
            boat_landing_vertical_rms
            / BOAT_LANDING_VERTICAL_LIMIT_M_S2
        ),
    }
    passed = {
        "nacelle": (
            ratios["nacelle_horizontal"] <= 1.0
            and ratios["nacelle_vertical"] <= 1.0
        ),
        "platform": ratios["platform_low_frequency_horizontal"] <= 1.0,
        "boat_landing": (
            ratios["boat_landing_horizontal"] <= 1.0
            and ratios["boat_landing_vertical"] <= 1.0
        ),
    }
    result = {
        "case_index": case_index,
        "wave_heading_deg": float(case[CASE_KEYS.index("wave_heading")]),
        "wave_height_m": float(case[7]),
        "wave_period_s": float(case[6]),
        "probability": float(probability),
        "hours_per_year": float(probability * HOURS_PER_YEAR),
        "nacelle_horizontal_accel_rms_m_s2": nacelle_horizontal_rms,
        "nacelle_vertical_accel_rms_m_s2": nacelle_vertical_rms,
        "platform_low_frequency_horizontal_accel_rms_m_s2":
            platform_horizontal_low_frequency_rms,
        "boat_landing_horizontal_accel_rms_m_s2":
            boat_landing_horizontal_rms,
        "boat_landing_vertical_accel_rms_m_s2":
            boat_landing_vertical_rms,
        "nacelle_pass": passed["nacelle"],
        "platform_pass": passed["platform"],
        "boat_landing_pass": passed["boat_landing"],
        "workable": all(passed.values()),
        "criticality_ratio": max(ratios.values()),
        **{f"{name}_limit_ratio": value for name, value in ratios.items()},
        **{f"{dof}_accel_rms": value
           for dof, value in acceleration_rms.items()},
        "displacement_psd_per_rad": displacement_psd,
        "acceleration_psd_per_hz": {
            dof: values * (2.0 * np.pi)
            for dof, values in acceleration_psd.items()
        },
        "frequencies_hz": frequencies_hz,
    }
    return result


def _write_case_results(results, output_dir, valid_hours, case_counts):
    summary_fields = [
        "case_index", "wave_heading_deg", "wave_height_m", "wave_period_s",
        "observation_count",
        "probability", "hours_per_year", "common_rank",
        "critical_rank_overall", "nacelle_horizontal_accel_rms_m_s2",
        "nacelle_vertical_accel_rms_m_s2",
        "platform_low_frequency_horizontal_accel_rms_m_s2",
        "boat_landing_horizontal_accel_rms_m_s2",
        "boat_landing_vertical_accel_rms_m_s2",
        "nacelle_pass", "platform_pass", "boat_landing_pass", "workable",
        "criticality_ratio",
        "nacelle_horizontal_limit_ratio", "nacelle_vertical_limit_ratio",
        "platform_low_frequency_horizontal_limit_ratio",
        "boat_landing_horizontal_limit_ratio",
        "boat_landing_vertical_limit_ratio",
        *(f"{dof}_accel_rms" for dof in DOFS),
    ]
    common_cases = sorted(
        (result for result in results if result["workable"]),
        key=lambda result: result["probability"],
        reverse=True,
    )[:MAX_PLOTS_PER_GROUP_AND_DOF]
    critical_cases = sorted(
        results,
        key=lambda result: (result["criticality_ratio"], result["probability"]),
        reverse=True,
    )[:MAX_PLOTS_PER_GROUP_AND_DOF]
    common_rank = {
        result["case_index"]: rank
        for rank, result in enumerate(common_cases, start=1)
    }
    critical_rank = {
        result["case_index"]: rank
        for rank, result in enumerate(critical_cases, start=1)
    }
    counts_by_case = {
        index: int(count)
        for index, count in enumerate(case_counts, start=1)
    }

    summary_path = output_dir / "case_workability.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields)
        writer.writeheader()
        for result in results:
            row = {
                name: result[name]
                for name in summary_fields
                if name in result
            }
            row.update({
                "observation_count": counts_by_case[result["case_index"]],
                "common_rank": common_rank.get(result["case_index"], ""),
                "critical_rank_overall": critical_rank.get(
                    result["case_index"], ""
                ),
            })
            writer.writerow(row)

    frequency_path = output_dir / "case_acceleration_spectra.csv"
    frequency_fields = [
        "case_index", "probability", "hours_per_year", "frequency_hz",
        *(
            f"{dof}_acceleration_psd_per_hz"
            for dof in DOFS
        ),
    ]
    with frequency_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=frequency_fields)
        writer.writeheader()
        for result in results:
            for frequency_index, frequency_hz in enumerate(
                    result["frequencies_hz"]):
                row = {
                    "case_index": result["case_index"],
                    "probability": result["probability"],
                    "hours_per_year": result["hours_per_year"],
                    "frequency_hz": frequency_hz,
                }
                row.update({
                    f"{dof}_acceleration_psd_per_hz":
                        result["acceleration_psd_per_hz"][dof][frequency_index]
                    for dof in DOFS
                })
                writer.writerow(row)

    total_probability = sum(result["probability"] for result in results)
    workable_probability = sum(
        result["probability"] for result in results if result["workable"]
    )
    summary_values = {
        "wave_heading_deg": results[0]["wave_heading_deg"],
        "input_hourly_observations": valid_hours[1],
        "observations_with_valid_wave_data": valid_hours[0],
        "observations_represented_by_retained_bins": int(sum(case_counts)),
        "observations_excluded_during_preprocessing":
            valid_hours[0] - int(sum(case_counts)),
        "valid_wave_probability": total_probability,
        "unclassified_hours_per_year":
            (1.0 - total_probability) * HOURS_PER_YEAR,
        "workable_hours_per_year": workable_probability * HOURS_PER_YEAR,
        "non_workable_hours_per_year":
            (total_probability - workable_probability) * HOURS_PER_YEAR,
        "hours_per_year_basis": HOURS_PER_YEAR,
        "nacelle_horizontal_limit_m_s2": NACELLE_HORIZONTAL_LIMIT_M_S2,
        "nacelle_vertical_limit_m_s2": NACELLE_VERTICAL_LIMIT_M_S2,
        "platform_low_frequency_horizontal_limit_m_s2":
            PLATFORM_LOW_FREQUENCY_LIMIT_M_S2,
        "platform_low_frequency_band_low_hz":
            PLATFORM_LOW_FREQUENCY_BAND_HZ[0],
        "platform_low_frequency_band_high_hz":
            PLATFORM_LOW_FREQUENCY_BAND_HZ[1],
        "boat_landing_horizontal_limit_m_s2":
            BOAT_LANDING_HORIZONTAL_LIMIT_M_S2,
        "boat_landing_vertical_limit_m_s2":
            BOAT_LANDING_VERTICAL_LIMIT_M_S2,
        "boat_landing_x_m": BOAT_LANDING_POINT_M[0],
        "boat_landing_y_m": BOAT_LANDING_POINT_M[1],
        "boat_landing_z_m": BOAT_LANDING_POINT_M[2],
        "boat_landing_metric":
            "platform-side point acceleration; CTV motion is not modeled",
    }
    summary_path = output_dir / "annual_workability_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric", "value"])
        writer.writerows(summary_values.items())

    print(f"Saved per-case workability results to {summary_path.parent / 'case_workability.csv'}")
    print(f"Saved acceleration spectra to {frequency_path}")
    print(f"Saved annual workability summary to {summary_path}")
    unclassified_hours = summary_values["unclassified_hours_per_year"]
    workable_hours = summary_values["workable_hours_per_year"]
    non_workable_hours = summary_values["non_workable_hours_per_year"]
    print("\nAnnual workability summary (8760 hours/year):")
    print(f"  Workable:     {workable_hours:,.1f} hours/year")
    print(f"  Non-workable: {non_workable_hours:,.1f} hours/year")
    print(f"  Unclassified: {unclassified_hours:,.1f} hours/year")
    if not common_cases:
        print("No cases meet all limits; no most-probable workable plots will be saved.")
    return common_cases, critical_cases, summary_values


def _plot_case_results(results, output_dir, common_cases, critical_cases):
    plots = (
        ("most_probable_workable", common_cases),
        ("most_critical", critical_cases),
    )
    by_case = {result["case_index"]: result for result in results}
    for folder_name, group in plots:
        for dof in DOFS:
            ordered = group
            if folder_name == "most_critical":
                ordered = sorted(
                    group,
                    key=lambda result: (
                        result[f"{dof}_accel_rms"],
                        result["criticality_ratio"],
                    ),
                    reverse=True,
                )
            for rank, selected in enumerate(
                    ordered[:MAX_PLOTS_PER_GROUP_AND_DOF], start=1):
                result = by_case[selected["case_index"]]
                frequencies = result["frequencies_hz"]
                psd = result["acceleration_psd_per_hz"][dof]
                fig, axis = plt.subplots(figsize=(8, 5), constrained_layout=True)
                axis.plot(frequencies, psd, linewidth=1.5)
                axis.set(
                    xlabel="Frequency (Hz)",
                    ylabel=f"Acceleration PSD [({DOF_UNITS[dof]})^2/Hz]",
                    title=(
                        f"{folder_name.replace('_', ' ').title()} #{rank}: "
                        f"{dof.capitalize()}, Case {result['case_index']} "
                        f"(Hs={result['wave_height_m']:.2f} m, "
                        f"Tp={result['wave_period_s']:.2f} s, "
                        f"P={result['probability']:.3%}, "
                        f"{result['hours_per_year']:.2f} h/year)"
                    ),
                )
                axis.grid(alpha=0.25)
                axis.spines[["top", "right"]].set_visible(False)
                plot_dir = output_dir / "plots" / folder_name / dof
                plot_dir.mkdir(parents=True, exist_ok=True)
                fig.savefig(
                    plot_dir / f"rank_{rank:02d}_case_{result['case_index']:04d}.png",
                    dpi=180,
                )
                plt.close(fig)
    print(f"Saved per-case DOF plots to {output_dir / 'plots'}")


def step2_workability():
    (
        cases,
        probabilities,
        counts,
        valid_observations,
        total_observations,
    ) = event_raster_to_cases()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sensitivity_results = []
    wave_heading_index = CASE_KEYS.index("wave_heading")
    for wave_heading in WAVE_HEADINGS_DEG:
        heading_cases = [case.copy() for case in cases]
        for case in heading_cases:
            case[wave_heading_index] = wave_heading

        design = load_design()
        design["cases"]["keys"] = CASE_KEYS
        design["cases"]["data"] = heading_cases
        model = run(design)
        case_results = []
        for case_index, (case, probability) in enumerate(
                zip(heading_cases, probabilities), start=1):
            case_metrics = model.results["case_metrics"][case_index - 1][0]
            case_results.append(
                _case_response(
                    model, case_metrics, case, case_index, probability
                )
            )
        heading_output_dir = (
            OUTPUT_DIR / f"wave_heading_{int(wave_heading):02d}deg"
        )
        heading_output_dir.mkdir(parents=True, exist_ok=True)
        common_cases, critical_cases, annual_summary = _write_case_results(
            case_results,
            heading_output_dir,
            (valid_observations, total_observations),
            counts,
        )
        _plot_case_results(
            case_results, heading_output_dir, common_cases, critical_cases
        )
        sensitivity_results.append(annual_summary)

    sensitivity_path = OUTPUT_DIR / "workability_sensitivity.csv"
    sensitivity_fields = [
        "wave_heading_deg",
        "valid_wave_probability",
        "workable_hours_per_year",
        "non_workable_hours_per_year",
        "unclassified_hours_per_year",
    ]
    with sensitivity_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=sensitivity_fields)
        writer.writeheader()
        writer.writerows(
            {
                field: result[field]
                for field in sensitivity_fields
            }
            for result in sensitivity_results
        )
    print(f"Saved wave-heading sensitivity summary to {sensitivity_path}")
    return model, case_results


if __name__ == "__main__":
    step2_workability()
