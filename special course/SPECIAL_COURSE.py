"""
Starter script for the DTU special course (RAFT part).
 
Step 1: run the VolturnUS-S example unchanged and inspect the results structure.
Step 2: load wave-state probabilities from the ERA5 preprocessing output.
 
Run from the RAFT/examples folder (or point YAML at the file).
"""
import csv
import copy
import numpy as np
import yaml
import raft
from raft.helpers import JONSWAP
from pathlib import Path
 
REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = Path(__file__).resolve().parent / "results"
DATA_DIR_NAME = "data"
YAML = REPO_ROOT / "designs" / "VolturnUS-S.yaml"
WAVE_DISTRIBUTION = (
    REPO_ROOT / "Pre_Processing" / "wave_results_2006_2025"
    / "raft_event_raster.csv"
)
STEADY_WIND_SPEED = 10.0
STEADY_TURBULENCE = 0.0
SENSITIVITY_WAVE_HEADINGS = (0.0, 15.0, 30.0, 45.0, 60.0)
 
KEYS_DEFAULT = ["wind_speed", "wind_heading", "turbulence", "turbine_status",
                "yaw_misalign", "wave_spectrum", "wave_period", "wave_height",
                "wave_heading"]  # check against the header of YOUR yaml
NACELLE_MOTION_CHANNELS = (
    "nacelle_surge_RA", "nacelle_sway_RA", "nacelle_heave_RA",
    "nacelle_roll_RA", "nacelle_pitch_RA", "nacelle_yaw_RA",
)
NACELLE_ACCELERATION_CHANNELS = (
    "nacelle_surge_accel_RA", "nacelle_sway_accel_RA",
    "nacelle_heave_accel_RA", "nacelle_roll_accel_RA",
    "nacelle_pitch_accel_RA", "nacelle_yaw_accel_RA",
)


def channel_rms(values):
    """Return the RMS represented by a complex frequency-domain response."""
    values = np.asarray(values, dtype=complex).squeeze()
    return float(np.sqrt(0.5 * np.sum(np.abs(values) ** 2)))


def nacelle_summary_values(case_metrics):
    values = {}
    for channel in NACELLE_MOTION_CHANNELS + NACELLE_ACCELERATION_CHANNELS:
        values[channel.replace("_RA", "_rms")] = channel_rms(
            case_metrics[channel][0]
        )
    return values


def load_design(path=YAML):
    with open(path) as f:
        return yaml.load(f, Loader=yaml.FullLoader)
 
 
def run(design, display=1):
    model = raft.Model(design)
    model.analyzeUnloaded()
    model.analyzeCases(display=display, progress=True)
    return model
 
 
def wave_distribution_to_cases(
        csv_path=WAVE_DISTRIBUTION, heading=0.0,
        wind_speed=STEADY_WIND_SPEED, turbulence=STEADY_TURBULENCE,
        min_prob=1e-6):
    """Convert the ERA5 wave-state probability CSV into RAFT cases.

    The CSV is produced by ``Pre_Processing/wave_state_distribution.py``.
    Each retained bin becomes one JONSWAP case at the supplied bin centre.
    Retained conditional probabilities are used and renormalized. Wind is
    deliberately held fixed for this study and is not read from the CSV.
    """
    rows, probabilities = [], []
    required = {
        "hs_center_m", "tp_center_s", "retained_conditional_probability",
    }
    with Path(csv_path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not required <= set(reader.fieldnames):
            raise ValueError(
                f"{csv_path} must contain columns {sorted(required)}"
            )
        for record in reader:
            probability = float(record["retained_conditional_probability"])
            if not np.isfinite(probability) or probability < min_prob:
                continue
            hs = float(record["hs_center_m"])
            period = float(record["tp_center_s"])
            rows.append([
                float(wind_speed), heading, float(turbulence), "parked", 0,
                "JONSWAP", period, hs, heading,
            ])
            probabilities.append(probability)

    if not rows:
        raise ValueError(f"No wave cases found in {csv_path}")
    probabilities = np.asarray(probabilities, dtype=float)
    probabilities /= probabilities.sum()
    print(
        f"Loaded {len(rows)} wave cases from {csv_path} "
        f"(wind={wind_speed:g} m/s, turbulence={turbulence:g})"
    )
    return rows, probabilities


def save_natural_frequencies(model, output_dir):
    """Solve and save the linearized system natural frequencies and periods."""
    output_dir = Path(output_dir) / DATA_DIR_NAME
    output_dir.mkdir(parents=True, exist_ok=True)
    frequencies_hz, modes = model.solveEigen(display=0)
    frequencies_hz = np.real(np.asarray(frequencies_hz, dtype=float))

    mode_path = output_dir / "natural_modes.json"
    if len(model.fowtList) == 1 and hasattr(
            model.fowtList[0], "write_modes_json"):
        model.fowtList[0].write_modes_json(
            str(mode_path),
            frequencies_hz,
            modes,
        )

    with (output_dir / "natural_frequencies.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(["mode", "natural_frequency_hz", "natural_period_s"])
        for mode, frequency_hz in enumerate(frequencies_hz, start=1):
            writer.writerow([
                mode,
                frequency_hz,
                1.0 / frequency_hz if frequency_hz > 0.0 else np.inf,
            ])

    print(f"Saved natural frequencies to {output_dir / 'natural_frequencies.csv'}")
    if mode_path.exists():
        print(f"Saved mode shapes to {mode_path}")
    return frequencies_hz, modes


def save_plot_data(model, cases, probabilities, output_dir):
    """Save all frequency-domain data required by the plotting script."""
    output_dir = Path(output_dir) / DATA_DIR_NAME
    output_dir.mkdir(parents=True, exist_ok=True)
    frequencies_rad = np.asarray(model.results["freq_rad"], dtype=float)
    frequencies_hz = frequencies_rad / (2.0 * np.pi)
    fowt = model.fowtList[0]
    metrics = model.results["case_metrics"]
    response_names = (
        ("surge_RA", False),
        ("sway_RA", False),
        ("heave_RA", False),
        ("roll_RA", True),
        ("pitch_RA", True),
        ("yaw_RA", True),
        ("nacelle_surge_RA", False),
        ("nacelle_sway_RA", False),
        ("nacelle_heave_RA", False),
        ("nacelle_roll_RA", True),
        ("nacelle_pitch_RA", True),
        ("nacelle_yaw_RA", True),
        ("nacelle_surge_accel_RA", False),
        ("nacelle_sway_accel_RA", False),
        ("nacelle_heave_accel_RA", False),
        ("nacelle_roll_accel_RA", True),
        ("nacelle_pitch_accel_RA", True),
        ("nacelle_yaw_accel_RA", True),
    )
    psd_names = ("heave_PSD", "pitch_PSD", "surge_PSD", "yaw_PSD")
    summary_names = (
        "surge_std", "sway_std", "heave_std", "roll_std", "pitch_std",
        "yaw_std",
    )
    nacelle_summary_names = [
        channel.replace("_RA", "_rms")
        for channel in NACELLE_MOTION_CHANNELS
        + NACELLE_ACCELERATION_CHANNELS
    ]

    with (output_dir / "frequency_response.csv").open(
            "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "case_index", "probability", "wave_height_m", "wave_period_s",
            "frequency_hz", *psd_names,
            "surge_rao", "sway_rao", "heave_rao", "roll_rao",
            "pitch_rao", "yaw_rao", "nacelle_surge_rao",
            "nacelle_sway_rao", "nacelle_heave_rao", "nacelle_roll_rao",
            "nacelle_pitch_rao", "nacelle_yaw_rao",
            "nacelle_surge_accel_rao", "nacelle_sway_accel_rao",
            "nacelle_heave_accel_rao", "nacelle_roll_accel_rao",
            "nacelle_pitch_accel_rao", "nacelle_yaw_accel_rao",
        ])
        for case_index, case in enumerate(cases):
            case_metrics = metrics[case_index][0]
            wave_spectrum = JONSWAP(
                frequencies_rad,
                float(case[7]),
                float(case[6]),
                Gamma=float(case[9]) if len(case) > 9 else 0.0,
            )
            wave_amplitude = np.sqrt(2.0 * wave_spectrum * fowt.dw)
            responses = []
            for response_name, rotational in response_names:
                response = np.asarray(case_metrics[response_name])[0]
                response = np.asarray(response).squeeze()
                if response.ndim != 1 or response.size != len(frequencies_hz):
                    raise ValueError(
                        f"{response_name} must contain one frequency series; "
                        f"got shape {np.asarray(case_metrics[response_name]).shape}"
                    )
                if rotational:
                    response = response * np.pi / 180.0
                responses.append(np.abs(np.divide(
                    response,
                    wave_amplitude,
                    out=np.zeros_like(response, dtype=complex),
                    where=wave_amplitude > 0.0,
                )))
            psds = [np.asarray(case_metrics[name], dtype=float) for name in psd_names]
            for frequency_index, frequency_hz in enumerate(frequencies_hz):
                writer.writerow([
                    case_index + 1,
                    probabilities[case_index],
                    case[7],
                    case[6],
                    frequency_hz,
                    *(psd[frequency_index] for psd in psds),
                    *(response[frequency_index] for response in responses),
                ])

    with (output_dir / "case_summary.csv").open(
            "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "case_index", "probability", "wave_height_m", "wave_period_s",
            *summary_names, *nacelle_summary_names,
        ])
        for case_index, case in enumerate(cases):
            case_metrics = metrics[case_index][0]
            writer.writerow([
                case_index + 1,
                probabilities[case_index],
                case[7],
                case[6],
                *(float(np.asarray(case_metrics[name]).squeeze())
                  for name in summary_names),
                *(nacelle_summary_values(case_metrics)[name]
                  for name in nacelle_summary_names),
            ])

    print(f"Saved plotting data to {output_dir / 'frequency_response.csv'}")
    print(f"Saved case summary to {output_dir / 'case_summary.csv'}")


def save_all_case_channels(model, output_dir):
    """Save every numeric frequency-domain channel for every ERA5 case."""
    output_dir = Path(output_dir) / DATA_DIR_NAME
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "all_frequency_channels.csv"
    frequencies_rad = np.asarray(model.results["freq_rad"], dtype=float)
    frequencies_hz = frequencies_rad / (2.0 * np.pi)
    frequency_count = len(frequencies_rad)
    fields = [
        "case_index", "channel", "component_index", "frequency_index",
        "frequency_rad_s", "frequency_hz", "period_s", "value_real",
        "value_imag", "value_amplitude", "value_phase_deg",
    ]

    def write_value(writer, case_index, channel, component_index, value,
                        frequency_index=None):
        complex_value = complex(value)
        if frequency_index is None:
                omega = frequency_hz_value = period = ""
                frequency_value = ""
        else:
                omega = frequencies_rad[frequency_index]
                frequency_hz_value = frequencies_hz[frequency_index]
                period = 1.0 / frequency_hz_value
                frequency_value = frequency_index
        writer.writerow({
                "case_index": case_index,
                "channel": channel,
                "component_index": component_index,
                "frequency_index": frequency_value,
                "frequency_rad_s": omega,
                "frequency_hz": frequency_hz_value,
                "period_s": period,
                "value_real": complex_value.real,
                "value_imag": complex_value.imag,
                "value_amplitude": abs(complex_value),
                "value_phase_deg": np.angle(complex_value, deg=True),
        })

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for case_index, case_results in enumerate(
                    model.results["case_metrics"].values(), start=1):
                metrics = case_results[0]
                for channel, raw_values in sorted(metrics.items()):
                    values = np.asarray(raw_values)
                    if not np.issubdtype(values.dtype, np.number):
                        continue
                    if values.ndim == 0:
                        write_value(writer, case_index, channel, "", values.item())
                        continue
                    frequency_axis = -1
                    if (values.shape[-1] != frequency_count
                            and values.shape[0] == frequency_count):
                        frequency_axis = 0
                    if values.shape[frequency_axis] != frequency_count:
                        for component_index, value in enumerate(values.flat):
                            write_value(
                                writer, case_index, channel, component_index, value
                            )
                        continue
                    values_by_frequency = np.moveaxis(values, frequency_axis, -1)
                    component_shape = values_by_frequency.shape[:-1]
                    for component_index in np.ndindex(component_shape or (1,)):
                        if component_shape:
                            component_values = values_by_frequency[component_index]
                            label = ",".join(str(i) for i in component_index)
                        else:
                            component_values = values_by_frequency
                            label = ""
                        for frequency_index, value in enumerate(component_values):
                            write_value(
                                writer, case_index, channel, label, value,
                                frequency_index,
                            )
    print(f"Saved all case channels to {path}")


def run_wave_direction_sensitivity(
        design, cases, probabilities, output_dir, case_indices,
        folder_name, headings=SENSITIVITY_WAVE_HEADINGS,
        selection_name=None):
    """Run selected cases at several wave headings."""
    selection_name = selection_name or folder_name.replace("_", " ")
    output_dir = (
        Path(output_dir) / DATA_DIR_NAME / "wave_heading_sensitivity"
        / folder_name
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    probabilities = np.asarray(probabilities, dtype=float)
    case_indices = np.asarray(case_indices, dtype=int)
    headings = tuple(float(heading) for heading in headings)

    sensitivity_cases = []
    case_metadata = []
    for rank, case_index in enumerate(case_indices, start=1):
        for heading in headings:
            case = list(cases[int(case_index)])
            case[8] = heading
            sensitivity_cases.append(case)
            case_metadata.append((rank, int(case_index), heading))

    sensitivity_design = copy.deepcopy(design)
    sensitivity_design["cases"] = {
        "keys": list(KEYS_DEFAULT),
        "data": sensitivity_cases,
    }
    sensitivity_model = run(sensitivity_design, display=0)
    metrics = sensitivity_model.results["case_metrics"]

    channel_specs = (
        ("surge_std", "Surge RMS (m)"),
        ("sway_std", "Sway RMS (m)"),
        ("heave_std", "Heave RMS (m)"),
        ("roll_std", "Roll RMS (deg)"),
        ("pitch_std", "Pitch RMS (deg)"),
        ("yaw_std", "Yaw RMS (deg)"),
        ("AxRNA_std", "Nacelle longitudinal acceleration RMS (m/s²)"),
        *(
            (channel.replace("_RA", "_rms"), channel)
            for channel in NACELLE_MOTION_CHANNELS
            + NACELLE_ACCELERATION_CHANNELS
        ),
    )
    csv_path = output_dir / "response_by_heading.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "selection_label", "original_case_index", "probability",
            "wave_height_m", "wave_period_s", "wave_heading_deg",
            *(name for name, _ in channel_specs),
        ])
        for sensitivity_index, (rank, case_index, heading) in enumerate(
                case_metadata):
            fowt_metrics = metrics[sensitivity_index][0]
            values = []
            for name, _ in channel_specs:
                if name in nacelle_summary_values(fowt_metrics):
                    value = nacelle_summary_values(fowt_metrics)[name]
                else:
                    value = np.asarray(fowt_metrics[name]).squeeze()
                    value = float(np.ravel(value)[0])
                values.append(value)
            writer.writerow([
                f"{selection_name} case {rank}",
                case_index + 1,
                probabilities[case_index],
                cases[case_index][7],
                cases[case_index][6],
                heading,
                *values,
            ])

    print(f"Saved wave-direction sensitivity results to {csv_path}")
    print(f"Wave headings analyzed: {', '.join(f'{h:g}°' for h in headings)}")
    return sensitivity_model


def step2_workability():
    design = load_design()

    rows, probs = wave_distribution_to_cases()

    design["cases"]["keys"] = KEYS_DEFAULT
    design["cases"]["data"] = rows

    model = run(design)
    total_cases = len(rows)
    print(f"Case 1 out of {total_cases}:")
    print("Available result groups:", model.results.keys())
    print(
        "Available case-metric fields:",
        model.results["case_metrics"].keys(),
    )

    output_dir = RESULTS_DIR / "special_course_full"
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "case_probs.npy", probs)
    natural_frequencies_hz, _ = save_natural_frequencies(model, output_dir)
    save_plot_data(model, rows, probs, output_dir)
    save_all_case_channels(model, output_dir)
    exported_nacelle_channels = (
        NACELLE_MOTION_CHANNELS + NACELLE_ACCELERATION_CHANNELS
    )
    print("Exported nacelle channels:")
    for channel in exported_nacelle_channels:
        print(f"  - {channel}")
    probabilities = np.asarray(probs, dtype=float)
    common_case_indices = np.argsort(probabilities)[::-1][:5]
    summary_names = (
        "surge_std", "sway_std", "heave_std",
        "roll_std", "pitch_std", "yaw_std",
    )
    summary_values = np.array([
        [
            float(np.asarray(model.results["case_metrics"][case_index][0][name]).squeeze())
            for name in summary_names
        ]
        for case_index in range(len(rows))
    ])
    scale = np.maximum(np.max(summary_values, axis=0), 1e-12)
    scores = np.max(summary_values / scale, axis=1)
    critical_case_indices = np.argsort(scores)[::-1][:5]
    run_wave_direction_sensitivity(
        design, rows, probs, output_dir, common_case_indices,
        "common_cases", selection_name="Most probable",
    )
    run_wave_direction_sensitivity(
        design, rows, probs, output_dir, critical_case_indices,
        "critical_cases", selection_name="Highest response",
    )
    return model, probs

 
 
if __name__ == "__main__":
    step2_workability()