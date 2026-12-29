"""Compare OrcaFlex seed exports in each case folder with RAFT references.

Run from the repository root, for example::
            filename_no_wind = condition == "no_wind"

    python OrcaFlex_Validation/Analysis/compare_case_folders.py --max-seeds 6

RAFT references are deterministic frequency-domain results. Regular-wave
records are compared by harmonic amplitude; irregular records use statistics
and spectral variance. OrcaFlex wind/controller realizations are not reproduced.
"""

import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.signal import welch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import compare_regular_wave as regular


ROOT = regular.ROOT
VALIDATION_DIR = regular.VALIDATION_DIR
ORCAFLEX_ROOT = VALIDATION_DIR
RAFT_SCRIPT = ROOT / "examples" / "special_course_singlef.py"
DEFAULT_OUTPUT = VALIDATION_DIR / "Comparison" / "all_cases"
DOFS = regular.DOFS
CHANNEL_SETS = regular.CHANNEL_SETS
MAX_SEEDS = 6


def _first_match(pattern: str, values: list[str], default=None):
    for value in values:
        match = re.search(pattern, value, flags=re.IGNORECASE)
        if match:
            return match.group(1)
    return default


def parse_settings(folder_name: str, filenames: list[str], default_wind: float) -> dict:
    """Infer case settings from folder/file labels, preserving label conflicts."""
    labels = [folder_name, *filenames]
    height = _first_match(r"Hs[_-]?([0-9]+(?:\.[0-9]+)?)", labels)
    period = _first_match(r"Tp[_-]?([0-9]+(?:\.[0-9]+)?)", labels)
    heading = _first_match(r"Dir[_-]?([0-9]+(?:\.[0-9]+)?)", labels)
    gamma = _first_match(r"gamma[_-]?([0-9]+(?:\.[0-9]+)?)", labels)
    spectrum_labels = []
    for value in labels:
        if re.search(r"PM", value, flags=re.IGNORECASE):
            spectrum_labels.append("PM")
        if re.search(r"JONSWAP", value, flags=re.IGNORECASE):
            spectrum_labels.append("JONSWAP")
        if re.search(r"regular", value, flags=re.IGNORECASE):
            spectrum_labels.append("regular")
    distinct_spectra = list(dict.fromkeys(spectrum_labels))
    spectrum = distinct_spectra[0] if distinct_spectra else "unknown"
    if "PM" in distinct_spectra:
        spectrum = "PM"
    elif "JONSWAP" in distinct_spectra:
        spectrum = "JONSWAP"
    elif "regular" in distinct_spectra:
        spectrum = "regular"

    no_wind = any(re.search(r"nowind|no[_-]?wind", name, re.IGNORECASE)
                  for name in filenames)
    wind_speed = 0.0 if no_wind else float(default_wind)
    gamma_value = float(gamma) if gamma is not None else (1.0 if spectrum == "PM" else 3.3)
    return {
        "wave_height_m": float(height) if height is not None else None,
        "wave_period_s": float(period) if period is not None else None,
        "wave_heading_deg": float(heading) if heading is not None else 0.0,
        "spectrum": spectrum,
        "gamma": gamma_value,
        "wind_speed_m_s": wind_speed,
        "spectrum_labels": distinct_spectra,
        "spectrum_label_conflict": len(distinct_spectra) > 1,
        "settings_source": "folder/file labels; OrcaFlex run-specific settings unverified",
        "wind_speed_source": "no-wind filename" if no_wind else "CLI default; run-specific setting unverified",
    }


def _classify_file(path: Path) -> tuple[str, str, str]:
    """Return wind condition, export family, and seed label for a CSV path."""
    stem = path.stem
    no_wind = bool(re.search(r"nowind|no[_-]?wind", stem, re.IGNORECASE))
    condition = "no_wind" if no_wind else "wind"
    seed_match = re.search(r"_(\d+)$", stem)
    seed = str(int(seed_match.group(1))) if seed_match else "single"
    if re.search(r"_floater(?:_|$)", stem, re.IGNORECASE):
        family = "floater"
    elif stem.lower().startswith("volturnus"):
        family = "VolTurnUS"
    elif stem.lower().startswith("iea15mw"):
        family = "IEA15MW"
    elif stem.lower().startswith("nacelle"):
        family = "Nacelle"
    else:
        family = "unknown"
    return condition, family, seed


def discover_cases(case_root: Path, max_seeds: int = MAX_SEEDS,
                   default_wind: float = 17.1) -> list[dict]:
    """Discover top-level case folders, pairing same-suffix exports as seeds."""
    if not 1 <= max_seeds <= MAX_SEEDS:
        raise ValueError(f"max_seeds must be between 1 and {MAX_SEEDS}.")
    cases = []
    excluded = {"comparison", "raos", "__pycache__"}
    case_root = Path(case_root)
    folders = sorted(
        path for path in case_root.iterdir()
        if path.is_dir() and path.name.lower() not in excluded
    )
    if any(case_root.glob("*.csv")):
        folders.append(case_root)
    for folder in folders:
        files = sorted(folder.glob("*.csv"))
        if not files and folder == case_root:
            files = sorted(
                path for path in folder.rglob("*.csv")
                if "comparison" not in path.parts
            )
        if not files:
            continue
        first_order = folder.name.lower() == "only_first_order_wave_forces"
        settings_label = folder.parent.name if first_order else folder.name
        case_label = (
            f"{settings_label}_first_order" if first_order else settings_label
        )
        grouped = {}
        for path in files:
            condition, family, seed = _classify_file(path)
            grouped.setdefault(condition, {}).setdefault(seed, {})[family] = path
        for condition, seeds in sorted(grouped.items()):
            selected_seeds = sorted(seeds, key=lambda value: (value == "single", int(value) if value.isdigit() else 0))[:max_seeds]
            selected = {seed: seeds[seed] for seed in selected_seeds}
            expected_families = {
                family for exports in selected.values() for family in exports
            }
            case_files = [path for group in selected.values() for path in group.values()]
            settings = parse_settings(
                settings_label, [path.name for path in case_files], default_wind
            )
            filename_no_wind = condition == "no_wind"
            if condition == "no_wind" or default_wind == 0:
                condition = "no_wind"
                settings["wind_speed_m_s"] = 0.0
                settings["wind_speed_source"] = (
                    "user-specified comparison wind speed"
                    if default_wind == 0 and not filename_no_wind
                    else "no-wind filename"
                )
            cases.append({
                "case_id": f"{case_label}_{condition}",
                "folder": folder,
                "wind_condition": condition,
                "settings": settings,
                "seeds": selected,
                "seed_count": len(selected),
                "seed_limit": max_seeds,
                "missing_seed_families": {
                    seed: sorted(expected_families - set(exports))
                    for seed, exports in selected.items()
                    if expected_families - set(exports)
                },
            })
    return cases


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_raft_reference(raft_dir: Path) -> tuple[dict, dict[str, dict]]:
    raft_csv = raft_dir / "selected_response.csv"
    full_csv = raft_dir / "full_frequency_response.csv"
    spectrum_plot = raft_dir / "spectrum.png"
    if not raft_csv.is_file() or not full_csv.is_file():
        raise FileNotFoundError(
            f"Expected existing RAFT reference files in {raft_dir}."
        )
    with raft_csv.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"RAFT response CSV is empty: {raft_csv}")
    raft_frequency = float(rows[0]["selected_frequency_hz"])
    responses = {
        row["dof"]: {
            "amplitude": float(row["displacement_amplitude"]),
            "phase_deg": float(row["displacement_phase_deg"]),
            "wave_amplitude_m": float(row["wave_amplitude_m"]),
        }
        for row in rows
    }
    full = {}
    with full_csv.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            dof = row["dof"]
            full.setdefault(dof, []).append({
                "frequency_hz": float(row["frequency_hz"]),
                "displacement_psd": float(row["displacement_psd"]),
            })
    raft_meta = {
        "selected_frequency_hz": raft_frequency,
        "wave_amplitude_m": responses[rows[0]["dof"]]["wave_amplitude_m"],
        "frequency_step_hz": float(np.median(np.diff([
            row["frequency_hz"] for row in full.get("surge", [])
        ]))),
        "max_frequency_hz": max(
            row["frequency_hz"] for row in full.get("surge", [])
        ),
        "response_csv": str(raft_csv),
        "full_response_csv": str(full_csv),
        "spectrum_plot": str(spectrum_plot),
    }
    return raft_meta, {"selected": responses, "full": full}


def _run_raft(
    case: dict,
    output: Path,
    design: Path,
    max_frequency_hz: float | None = None,
    min_frequency_hz: float | None = None,
) -> tuple[dict, dict[str, dict]]:
    settings = case["settings"]
    if settings["wave_height_m"] is None or settings["wave_period_s"] is None:
        raise ValueError(f"Could not parse Hs/Tp from {case['case_id']}.")
    raft_dir = output / "raft" / case["case_id"]
    raft_csv = raft_dir / "selected_response.csv"
    full_csv = raft_dir / "full_frequency_response.csv"
    spectrum_plot = raft_dir / "spectrum.png"
    subprocess.run([
        sys.executable, str(RAFT_SCRIPT),
        "--design", str(design),
        "--period", str(settings["wave_period_s"]),
        "--height", str(settings["wave_height_m"]),
        "--heading", str(settings["wave_heading_deg"]),
        "--wind-speed", str(settings["wind_speed_m_s"]),
        "--turbulence", "0",
        "--gamma", str(settings["gamma"]),
        "--max-freq", str(
            max_frequency_hz
            if max_frequency_hz is not None
            else max(0.15, 3.0 / settings["wave_period_s"])
        ),
        *(
            ["--min-freq", str(min_frequency_hz)]
            if min_frequency_hz is not None else []
        ),
        "--align-orcaflex-mooring",
        "--output", str(raft_csv),
        "--full-output", str(full_csv),
        "--spectrum-plot", str(spectrum_plot),
        "--quiet",
    ], cwd=ROOT, check=True)
    return _load_raft_reference(raft_dir)


def _available_channel_sets(channels: dict[str, np.ndarray]) -> dict[str, tuple[str, ...]]:
    available = {}
    for name, columns in CHANNEL_SETS.items():
        if all(column in channels for column in columns):
            available[name] = columns
    return available


def _raft_std(full: dict, dof: str) -> float | None:
    rows = full.get(dof, [])
    if len(rows) < 2:
        return None
    frequencies = np.asarray([row["frequency_hz"] for row in rows])
    density = np.asarray([row["displacement_psd"] for row in rows])
    omega_step = float(np.median(np.diff(frequencies)) * 2.0 * np.pi)
    return float(np.sqrt(max(np.sum(density) * omega_step, 0.0)))


def _metric_rows(case: dict, raft_data: dict | None) -> list[dict]:
    settings = case["settings"]
    is_regular = settings["spectrum"] == "regular"
    frequency = 1.0 / settings["wave_period_s"] if settings["wave_period_s"] else None
    results = []
    for seed, exports in case["seeds"].items():
        for family, path in exports.items():
            time, channels = regular.read_orcaflex_export(path)
            channel_sets = _available_channel_sets(channels)
            if not channel_sets:
                raise ValueError(f"No complete six-DOF channel family in {path}.")
            wave_channel = "Sea surface Z" if "Sea surface Z" in channels else None
            sample_rate = 1.0 / float(np.median(np.diff(time)))
            for channel_set, columns in channel_sets.items():
                values = np.column_stack([channels[column] for column in columns])
                for index, dof in enumerate(DOFS):
                    signal = values[:, index]
                    row = {
                        "case_id": case["case_id"],
                        "seed": seed,
                        "export_family": family,
                        "source_file": str(path),
                        "channel_set": channel_set,
                        "dof": dof,
                        "unit": regular.UNIT_BY_DOF[dof],
                        "sample_count": len(time),
                        "duration_s": float(time[-1] - time[0]),
                        "mean": float(np.mean(signal)),
                        "std": float(np.std(signal)),
                        "rms": float(np.sqrt(np.mean(signal**2))),
                        "minimum": float(np.min(signal)),
                        "maximum": float(np.max(signal)),
                        "wave_channel": wave_channel,
                    }
                    if is_regular:
                        harmonic = regular.fit_harmonic(time, signal, frequency)
                        wave_amplitude = (
                            regular.fit_harmonic(time, channels[wave_channel], frequency)["amplitude"]
                            if wave_channel else settings["wave_height_m"] / 2.0
                        )
                        raft_response = raft_data["selected"][dof] if raft_data else None
                        raft_wave = raft_response["wave_amplitude_m"] if raft_response else None
                        raft_amplitude = (
                            raft_response["amplitude"] / raft_wave * wave_amplitude
                            if raft_response and raft_wave and raft_wave > 0 else None
                        )
                        row.update({
                            "metric_type": "regular_harmonic",
                            "frequency_hz": frequency,
                            "wave_amplitude_m": wave_amplitude,
                            "harmonic_amplitude": harmonic["amplitude"],
                            "harmonic_rms": harmonic["harmonic_rms"],
                            "fit_residual_rms": harmonic["residual_rms"],
                            "raft_amplitude_scaled": raft_amplitude,
                            "amplitude_difference": (
                                harmonic["amplitude"] - raft_amplitude
                                if raft_amplitude is not None else None
                            ),
                        })
                    else:
                        segment = min(len(time), max(4, round(200.0 * sample_rate)))
                        frequencies, density = welch(
                            signal, fs=sample_rate, window="hann",
                            nperseg=segment, noverlap=segment // 2,
                            detrend="constant",
                        )
                        spectral_variance = float(np.trapezoid(density, frequencies))
                        predicted_std = _raft_std(raft_data["full"], dof) if raft_data else None
                        row.update({
                            "metric_type": "irregular_statistics",
                            "spectral_variance": spectral_variance,
                            "spectral_std": float(np.sqrt(max(spectral_variance, 0.0))),
                            "raft_spectral_std": predicted_std,
                            "std_difference": (
                                float(np.std(signal)) - predicted_std
                                if predicted_std is not None else None
                            ),
                            "psd_peak_frequency_hz": float(frequencies[int(np.argmax(density))]),
                        })
                    results.append(row)
    return results


def _write_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _group_summary(metrics: list[dict]) -> list[dict]:
    keys = ("case_id", "export_family", "channel_set", "dof", "metric_type")
    grouped = {}
    for row in metrics:
        key = tuple(row[name] for name in keys)
        grouped.setdefault(key, []).append(row)
    summary = []
    metric_fields = (
        "mean", "std", "rms", "harmonic_amplitude", "harmonic_rms",
        "fit_residual_rms", "spectral_std", "raft_amplitude_scaled",
        "raft_spectral_std", "amplitude_difference", "std_difference",
    )
    for key, rows in grouped.items():
        output = dict(zip(keys, key))
        output["seed_count"] = len({row["seed"] for row in rows})
        output["sample_count"] = len(rows)
        for field in metric_fields:
            values = np.asarray(
                [row[field] for row in rows if row.get(field) is not None],
                dtype=float,
            )
            if len(values):
                output[f"{field}_mean"] = float(np.mean(values))
                output[f"{field}_sample_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        summary.append(output)
    return summary


def _write_report(
    path: Path,
    cases: list[dict],
    metrics: list[dict],
    skip_raft: bool,
    wave_order_description: str | None,
) -> None:
    lines = [
        "# OrcaFlex seed comparison with RAFT",
        "",
        f"Conditions analyzed: {len(cases)}. Seed limit per condition: {MAX_SEEDS}.",
        "",
        "RAFT references are deterministic frequency-domain calculations. "
        "Wind/controller time histories and OrcaFlex random seeds are not reproduced.",
        "Folder/file labels and the available root model export do not verify "
        "run-specific settings for every seed; inspect the manifest before interpreting differences.",
        "",
        "## Conditions",
        "",
        "| Condition | Spectrum labels | Hs [m] | Tp [s] | Heading [deg] | Gamma | Wind [m/s] | Seeds | Exports |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for case in cases:
        settings = case["settings"]
        families = sorted({family for group in case["seeds"].values() for family in group})
        lines.append(
            f"| {case['case_id']} | {', '.join(settings['spectrum_labels']) or 'unknown'} | "
            f"{settings['wave_height_m']} | {settings['wave_period_s']} | "
            f"{settings['wave_heading_deg']} | {settings['gamma']} | "
            f"{settings['wind_speed_m_s']} | {case['seed_count']} | {', '.join(families)} |"
        )
    lines.extend([
        "",
        "## Metric interpretation",
        "",
        "Regular cases use the OrcaFlex harmonic amplitude at 1/Tp and scale the RAFT "
        "selected component by the measured (or nominal H/2) wave amplitude. RAFT's "
        "single-frequency helper still runs a full JONSWAP spectrum; this is a linear "
        "component comparison, not a monochromatic RAFT simulation.",
        "",
        "Only the platform export (VolTurnUS, or floater if that is the available "
        "platform export) is compared with RAFT platform DOFs. Turbine and nacelle "
        "exports are not compared against platform responses.",
        "Irregular cases report OrcaFlex time-history statistics and Welch spectral "
        "variance alongside integrated RAFT displacement spectra. RAFT standard "
        "deviation is deterministic, not seed-specific, and excludes OrcaFlex stochastic effects.",
        "RAFT mooring added-mass and drag coefficients are aligned to OrcaFlex. "
        "RAFT uses one mooring diameter while OrcaFlex distinguishes structural OD "
        "from hydrodynamic drag diameter; see the manifest for this limitation.",
        "",
        f"RAFT execution was {'skipped' if skip_raft else 'performed'}.",
        f"OrcaFlex wave-load setup: {wave_order_description or 'not specified'}.",
        f"Per-seed metrics: {len(metrics)} rows in `per_seed_metrics.csv`.",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def run(case_root: Path = ORCAFLEX_ROOT, output: Path = DEFAULT_OUTPUT,
        max_seeds: int = MAX_SEEDS, wind_speed: float = 17.1,
        design: Path = ROOT / "designs" / "VolturnUS-S.yaml",
        skip_raft: bool = False, case_name: str | None = None,
        raft_max_frequency: float | None = None,
        raft_min_frequency: float | None = None,
        reuse_raft: bool = False,
        wave_order_description: str | None = None) -> list[dict]:
    output = Path(output).resolve()
    cases = discover_cases(case_root, max_seeds, wind_speed)
    if case_name:
        cases = [case for case in cases
                 if case_name.lower() in case["folder"].name.lower()]
    if not cases:
        raise ValueError("No case folders matched the requested selection.")
    output.mkdir(parents=True, exist_ok=True)
    all_metrics = []
    manifest = {
        "max_seeds_per_condition": max_seeds,
        "default_wind_speed_m_s": wind_speed,
        "raft_design": str(Path(design).resolve()),
        "raft_turbine_status": "parked (current singlef helper)",
        "raft_max_frequency_hz": raft_max_frequency,
        "raft_frequency_step_hz": raft_min_frequency,
        "reuse_existing_raft_reference": reuse_raft,
        "orcaflex_wave_load_description": wave_order_description,
        "raft_mooring_alignment": {
            "moorMod": 2,
            "water_density_kg_m3": 1025.0,
            "transverse_added_mass": 1.0,
            "tangential_added_mass": 1.0,
            "transverse_drag": 2.0,
            "tangential_drag": 1.15,
            "design_line_diameter_m_preserved": 0.333,
            "note": "RAFT uses one line diameter; OrcaFlex separates structural OD and drag diameter.",
        },
        "limitations": [
            "RAFT parked mode does not reproduce OrcaFlex controller/aerodynamic loads or stochastic wind realizations.",
            "Folder/file labels are not run-specific proof of OrcaFlex conditions.",
            "Direction mapping and motion reference frames remain unverified.",
        ],
        "cases": [],
    }
    for case in cases:
        raft_meta = None
        raft_data = None
        if not skip_raft:
            if reuse_raft:
                raft_meta, raft_data = _load_raft_reference(
                    output / "raft" / case["case_id"]
                )
            else:
                raft_meta, raft_data = _run_raft(
                    case,
                    output,
                    Path(design).resolve(),
                    max_frequency_hz=raft_max_frequency,
                    min_frequency_hz=raft_min_frequency,
                )
        metric_rows = _metric_rows(case, raft_data)
        available_families = {
            family
            for exports in case["seeds"].values()
            for family in exports
        }
        platform_family = (
            "VolTurnUS" if "VolTurnUS" in available_families else "floater"
        )
        metrics = [
            row for row in metric_rows
            if row["export_family"] == platform_family
        ]
        all_metrics.extend(metrics)
        case_manifest = {
            "case_id": case["case_id"],
            "folder": str(case["folder"]),
            "settings": case["settings"],
            "seed_count": case["seed_count"],
            "seed_limit": case["seed_limit"],
            "missing_seed_families": case["missing_seed_families"],
            "raft": raft_meta,
            "raft_frequency_step_hz": (
                raft_meta["frequency_step_hz"] if raft_meta else None
            ),
            "raft_max_frequency_hz": (
                raft_meta["max_frequency_hz"] if raft_meta else None
            ),
            "inputs": [
                {"path": str(path), "sha256": _sha256(path)}
                for seed_exports in case["seeds"].values()
                for path in seed_exports.values()
            ],
        }
        manifest["cases"].append(case_manifest)
    _write_rows(output / "per_seed_metrics.csv", all_metrics)
    _write_rows(output / "condition_summary.csv", _group_summary(all_metrics))
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    _write_report(
        output / "comparison_report.md",
        cases,
        all_metrics,
        skip_raft,
        wave_order_description,
    )
    print(f"Compared {len(cases)} conditions and wrote {len(all_metrics)} metric rows to {output}")
    return all_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-root", type=Path, default=ORCAFLEX_ROOT)
    parser.add_argument("--case", help="Substring selecting a case-folder name.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-seeds", type=int, default=MAX_SEEDS)
    parser.add_argument(
        "--raft-max-frequency", type=float,
        help="Optional RAFT upper frequency cutoff [Hz].",
    )
    parser.add_argument(
        "--raft-frequency-step", type=float,
        help="Optional RAFT frequency step/lower cutoff [Hz].",
    )
    parser.add_argument(
        "--reuse-raft", action="store_true",
        help="Use RAFT CSVs already present under the output directory.",
    )
    parser.add_argument(
        "--wave-order-description",
        help="Record the OrcaFlex wave-load setup and any verification caveat.",
    )
    parser.add_argument("--wind-speed", type=float, default=17.1,
                        help="Default RAFT wind input; run-specific OrcaFlex settings are unverified.")
    parser.add_argument("--design", type=Path, default=ROOT / "designs" / "VolturnUS-S.yaml")
    parser.add_argument("--skip-raft", action="store_true",
                        help="Generate OrcaFlex metrics without RAFT reference values.")
    args = parser.parse_args()
    run(args.case_root, args.output, args.max_seeds, args.wind_speed,
        args.design, args.skip_raft, args.case, args.raft_max_frequency,
        args.raft_frequency_step, args.reuse_raft,
        args.wave_order_description)


if __name__ == "__main__":
    main()