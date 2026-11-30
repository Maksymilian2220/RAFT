"""Sweep critical and common JONSWAP bins over wave headings in RAFT.

The mooring setup is aligned with the OrcaFlex line coefficients by enabling
MoorPy's dynamic lumped-mass mode (moorMod=2). The wave cases use the same
Hs/Tp/gamma convention as RAFT's special-course JONSWAP implementation.
"""

import argparse
import copy
import csv
import json
import threading
import time
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DESIGN = REPO_ROOT / "designs" / "VolturnUS-S.yaml"
DEFAULT_OUTPUT = REPO_ROOT / "results" / "raft_direction_bin_sweep"

HEADINGS = (0.0, 15.0, 30.0, 45.0, 60.0)
RESPONSE_NAMES = (
    "surge_std",
    "sway_std",
    "heave_std",
    "roll_std",
    "pitch_std",
    "yaw_std",
)

CRITICAL_BINS = (
    ("critical_1", 2.375, 18.875),
    ("critical_2", 1.875, 21.125),
    ("critical_3", 2.375, 18.625),
    ("critical_4", 2.375, 17.875),
)

COMMON_BINS = (
    ("common_0deg", 1.125, 8.875),
    ("common_30deg", 0.125, 9.875),
    ("common_60deg", 0.125, 8.375),
)

CASE_KEYS = (
    "wind_speed",
    "wind_heading",
    "turbulence",
    "turbine_status",
    "yaw_misalign",
    "wave_spectrum",
    "wave_period",
    "wave_height",
    "wave_heading",
    "wave_gamma",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, default=DEFAULT_DESIGN)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--wind-speed", type=float, default=10.0)
    parser.add_argument("--wind-heading", type=float, default=0.0)
    parser.add_argument("--turbulence", type=float, default=0.0)
    parser.add_argument("--turbine-status", choices=("parked", "operating"),
                        default="parked")
    parser.add_argument("--yaw-misalign", type=float, default=0.0)
    parser.add_argument("--limit", type=int,
                        help="Run only the first N cases for validation")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the case matrix without running RAFT")
    return parser.parse_args()


def load_design(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        design = yaml.load(handle, Loader=yaml.FullLoader)
    if not isinstance(design, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return design


def align_mooring(design: dict) -> None:
    """Enable dynamic MoorPy and align the mooring coefficients."""
    mooring = design["mooring"]
    mooring["moorMod"] = 2
    mooring["water_density"] = 1025.0

    line_types = mooring["line_types"]
    if len(line_types) != 1:
        raise ValueError(
            "This sweep currently requires exactly one mooring line type"
        )

    line_type = line_types[0]
    line_type["diameter"] = 0.185
    line_type["mass_density"] = 685.0
    line_type["stiffness"] = 3270e6
    line_type["transverse_added_mass"] = 1.0
    line_type["tangential_added_mass"] = 1.0
    line_type["transverse_drag"] = 2.0
    line_type["tangential_drag"] = 1.15


def make_case_matrix(args: argparse.Namespace) -> list[dict]:
    cases = []
    batches = (("critical", CRITICAL_BINS), ("common", COMMON_BINS))
    for batch_name, bins in batches:
        for bin_name, hs, tp in bins:
            for heading in HEADINGS:
                # Gamma 1.0 is RAFT's IEC rule for every retained bin here.
                # Tp/sqrt(Hs) > 5, so gamma 1.0 is selected rather than 3.3.
                cases.append({
                    "batch": batch_name,
                    "bin": bin_name,
                    "hs_m": hs,
                    "tp_s": tp,
                    "heading_deg": heading,
                    "gamma": 1.0,
                    "values": [
                        args.wind_speed,
                        args.wind_heading,
                        args.turbulence,
                        args.turbine_status,
                        args.yaw_misalign,
                        "JONSWAP",
                        tp,
                        hs,
                        heading,
                        1.0,
                    ],
                })
    return cases


def print_case_matrix(cases: list[dict]) -> None:
    print("batch,bin,hs_m,tp_s,gamma,heading_deg")
    for case in cases:
        print(
            f"{case['batch']},{case['bin']},{case['hs_m']:.3f},"
            f"{case['tp_s']:.3f},{case['gamma']:.1f},{case['heading_deg']:.1f}"
        )


def run_sweep(
    design: dict,
    cases: list[dict],
    status_path: Path,
) -> tuple[list[dict], np.ndarray]:
    import raft

    sweep_design = copy.deepcopy(design)
    sweep_design["cases"] = {
        "keys": list(CASE_KEYS),
        "data": [case["values"] for case in cases],
    }

    model = raft.Model(sweep_design)
    model.analyzeUnloaded()

    started = time.monotonic()
    stop_heartbeat = threading.Event()

    status_path.parent.mkdir(parents=True, exist_ok=True)

    def write_status(state: str, elapsed_seconds: float) -> None:
        status = {
            "state": state,
            "case_count": len(cases),
            "elapsed_seconds": round(elapsed_seconds, 1),
            "elapsed_minutes": round(elapsed_seconds / 60.0, 2),
        }
        with status_path.open("w", encoding="utf-8") as handle:
            json.dump(status, handle, indent=2)

    write_status("running", 0.0)

    def heartbeat() -> None:
        while not stop_heartbeat.wait(30.0):
            elapsed = time.monotonic() - started
            write_status("running", elapsed)
            print(
                f"[RAFT sweep] elapsed {elapsed / 60.0:.1f} min; "
                f"solving {len(cases)} cases",
                flush=True,
            )

    heartbeat_thread = threading.Thread(target=heartbeat, daemon=True)
    heartbeat_thread.start()

    try:
        model.analyzeCases(display=0, progress=True)
    finally:
        stop_heartbeat.set()
        heartbeat_thread.join(timeout=1.0)

    elapsed = time.monotonic() - started
    write_status("completed", elapsed)
    print(
        f"[RAFT sweep] completed {len(cases)} cases in "
        f"{elapsed / 60.0:.1f} min",
        flush=True,
    )

    rows = []
    raw = np.zeros((len(cases), len(RESPONSE_NAMES)), dtype=float)

    for case_index, case in enumerate(cases):
        metrics = model.results["case_metrics"][case_index][0]
        values = []
        for response_index, name in enumerate(RESPONSE_NAMES):
            value = float(np.asarray(metrics[name]).squeeze())
            values.append(value)
            raw[case_index, response_index] = value

        row = {
            "batch": case["batch"],
            "bin": case["bin"],
            "hs_m": case["hs_m"],
            "tp_s": case["tp_s"],
            "gamma": case["gamma"],
            "heading_deg": case["heading_deg"],
            **dict(zip(RESPONSE_NAMES, values)),
        }
        rows.append(row)

    return rows, raw


def write_results(output: Path, rows: list[dict], raw: np.ndarray) -> None:
    output.mkdir(parents=True, exist_ok=True)

    scales = np.maximum(np.max(raw, axis=0), 1e-12)
    normalized = raw / scales
    normalized_scores = np.max(normalized, axis=1)

    ranked_rows = []
    for index, row in enumerate(rows):
        ranked_rows.append({
            **row,
            "normalized_max_score": float(normalized_scores[index]),
        })

    fieldnames = [
        "batch", "bin", "hs_m", "tp_s", "gamma", "heading_deg",
        *RESPONSE_NAMES,
        "normalized_max_score",
    ]

    raw_path = output / "response_by_heading.csv"
    with raw_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(ranked_rows)

    ranked_rows.sort(key=lambda row: row["normalized_max_score"], reverse=True)
    rank_path = output / "ranked_cases.csv"
    with rank_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(ranked_rows)

    print(f"Wrote {raw_path}")
    print(f"Wrote {rank_path}")
    print("Top combination:")
    top = ranked_rows[0]
    print(
        f"  {top['batch']} / {top['bin']}: Hs={top['hs_m']:.3f} m, "
        f"Tp={top['tp_s']:.3f} s, heading={top['heading_deg']:.1f} deg, "
        f"normalized score={top['normalized_max_score']:.6g}"
    )


def main() -> int:
    args = parse_args()
    cases = make_case_matrix(args)

    if args.dry_run:
        print_case_matrix(cases)
        return 0

    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit must be positive")
        cases = cases[:args.limit]

    design = load_design(args.design)
    align_mooring(design)

    print(
        f"Running {len(cases)} RAFT cases with moorMod=2, "
        f"wind={args.wind_speed:g} m/s, turbine={args.turbine_status}"
    )
    status_path = args.output / "run_status.json"
    try:
        rows, raw = run_sweep(design, cases, status_path)
    except Exception as error:
        status_path.parent.mkdir(parents=True, exist_ok=True)
        status = {
            "state": "failed",
            "case_count": len(cases),
            "error": str(error),
        }
        with status_path.open("w", encoding="utf-8") as handle:
            json.dump(status, handle, indent=2)
        raise
    write_results(args.output, rows, raw)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
