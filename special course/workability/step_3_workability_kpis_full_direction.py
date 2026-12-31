
"""Workability of the VolturnUS-S for all wave headings: rms and 3-hour maximum.

Single file. Stage 1 runs RAFT once per heading and stores the complex motion
spectra (slow, cached, headings in parallel). Stage 2 evaluates the KPIs and
draws the figures from that cache, so limits, factors and durations can be
changed without running RAFT again.

    python step_3_workability_kpis_full_direction.py           # reuse cache
    python step_3_workability_kpis_full_direction.py --rerun   # new RAFT runs

Every heading gets its own folder with all tables and figures. The comparison
between headings is written to the main output folder.
"""

import argparse
import csv
import hashlib
import inspect
import json
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

# One thread per process: headings already run in parallel.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from tqdm.auto import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
YAML = REPO_ROOT / "designs" / "VolturnUS-S.yaml"
RASTER = (REPO_ROOT / "Pre_Processing" / "wave_results_2006_2025"
          / "raft_event_raster.csv")
OUTPUT_DIR = Path(__file__).resolve().parent / "results" / "workability_kpis"
HOURS_PER_YEAR = 8760.0

# ------------------------------- settings ---------------------------------
MIN_FREQ_HZ = None         # lowest frequency AND frequency step; None: use yaml.
                           # 0.0025 resolves the pitch and heave resonances in
                           # long swell better, at about twice the run time
MAX_FREQ_HZ = 0.6          # yaml default is 0.4, ISO 6897 runs to 1 Hz
HYDRO = "mcf"              # "mcf": diffraction correction on circular columns
                           # "yaml": use the design file unchanged
# Waves relative to the platform x axis. The three-column platform repeats every
# 120 deg and is mirror symmetric, so 0 to 60 deg stands for the full circle.
WAVE_HEADINGS_DEG = (0, 15, 30, 45, 60)
# Share of time per heading after folding onto 0-60 deg. None: all directions
# equally likely (the end headings 0 and 60 then count half).
HEADING_SHARES = None
WORKERS = None             # parallel RAFT runs; None: one per CPU core, 1: off
HS_CUTOFF_M = 2.5          # cut-off already applied in preprocessing (plots only)

# Points relative to the platform reference point (z = 0 at the waterline).
# "nacelle" is read from the RAFT model. Add the real boat landing here.
LOCATIONS = {"platform": (0.0, 0.0, 0.0)}

# Every standard is checked twice: with the rms, and with the most probable
# maximum in this duration (Rayleigh, stationary sea state).
MAX_DURATION_H = 3.0
# Exposure for the dose-type KPIs (motion sickness, health), which have no maximum.
EXPOSURE_H = 8.0
HALF_STANCE_M = 0.25       # motion-induced interruptions: half the foot distance
COG_HEIGHT_M = 0.91

# A factor k scales a limit to k * limit. k < 1 is stricter, k > 1 more lenient.
LIMIT_FACTORS = (2.0, 1.5, 1.0, 0.75, 0.5, 0.25)

# Named KPI cases: a sea state is non-workable if ANY line is breached.
#   (location, KPI id, threshold name, factor k)
KPI_CASES = {
    "Nordforsk, rms": [
        ("nacelle", "nordforsk_rms", "Transit passenger", 1.0)],
    "Nordforsk, 3-h max": [
        ("nacelle", "nordforsk_max", "Transit passenger", 1.0)],
    "ISO 2631 comfort, 3-h max": [
        ("nacelle", "iso2631_comfort_max", "A little uncomfortable", 1.0)],
    "ISO 6897 general buildings, rms": [
        ("nacelle", "iso6897_rms", "General-purpose buildings", 1.0)],
    "ISO 6897 general buildings, 3-h max": [
        ("nacelle", "iso6897_max", "General-purpose buildings", 1.0)],
    "ISO 6897 offshore fixed, 3-h max": [
        ("nacelle", "iso6897_max", "Offshore fixed structures", 1.0)],
    "ISO 20283-5 workspaces, 3-h max": [
        ("nacelle", "iso20283_max", "Workspaces", 1.0)],
    "ABS comfort, 3-h max": [
        ("nacelle", "abs_comf_max", "COMF", 1.0)],
    "Motion sickness, 8 h exposure": [
        ("nacelle", "iso2631_sickness", "10 % vomiting", 1.0)],
}

# Grid beyond the preprocessing cut-off: at which Hs does each limit bite?
GRID_HS_M = (1.0, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0)
GRID_TP_S = (4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0, 14.0, 16.0)
MAX_STEEPNESS = 1 / 15     # Hs / (g Tp^2 / 2 pi)

# Case plots and Hs-Tp maps. {} becomes "rms" or "max"; dose KPIs have no {}.
#   (KPI id, threshold name, label, line style)
N_CASES = 5
MAP_LOCATION = "nacelle"
MAP_LIMITS = [
    ("nordforsk_{}", "Transit passenger", "Nordforsk transit passenger", "-"),
    ("iso6897_{}", "General-purpose buildings", "ISO 6897 general buildings", "-."),
    ("iso6897_{}", "Offshore fixed structures", "ISO 6897 offshore fixed", "--"),
    ("iso2631_comfort_{}", "A little uncomfortable",
     "ISO 2631 a little uncomfortable", ":"),
    ("iso20283_{}", "Workspaces", "ISO 20283-5 workspaces", (0, (8, 3))),
    ("abs_comf_{}", "COMF", "ABS comfort (COMF)", (0, (6, 1, 1, 1, 1, 1))),
    ("iso2631_sickness", "10 % vomiting", "Motion sickness 10 % (8 h)",
     (0, (1, 3))),
    ("iso2631_health_evdv", "Potential risk", "ISO 2631 health, eVDV (8 h)",
     (0, (12, 2))),
]
FACTOR_LINES = (0.25, 0.5, 0.75)   # thin lines at reduced limits
MIN_WAVE_ENERGY = 1e-3   # RAO shown only where S > this fraction of its peak

CASE_KEYS = ["wind_speed", "wind_heading", "turbulence", "turbine_status",
             "yaw_misalign", "wave_spectrum", "wave_period", "wave_height",
             "wave_heading"]


# ------------------------------- KPI engine -------------------------------
# Every KPI is reduced to the same shape:
#   values (C,)   one number per component (direction, 1/3-octave band, ...)
#   limits (T, C) one row per threshold, strict to lenient
#   ratio[t] = max over components of values / limits[t]
# and a sea state is non-workable for limit factor k if ratio[t] >= k.
G = 9.81

# Frequency weightings (ISO 2631-1 / ISO 8041 analytical filter magnitudes)
_INF = np.inf
_WEIGHTS = {
    #        f1            f2     f3         f4         Q4    f5      Q5    f6    Q6
    "Wk": (0.4,           100.0, 12.5,      12.5,      0.63, 2.37,   0.91, 3.35, 0.91),
    "Wd": (0.4,           100.0, 2.0,       2.0,       0.63, _INF,   1.0,  _INF, 1.0),
    "Wf": (0.08,          0.63,  _INF,      0.25,      0.86, 0.0625, 0.80, 0.1,  0.80),
    # Wm: ISO 2631-2 / ISO 6954 / ISO 20283-5. 1/(2*pi*f3) = 0.028 s, which is
    # exactly the factor between the velocity and acceleration limits there.
    "Wm": (10.0 ** -0.1,  100.0, 1 / (0.028 * 2 * np.pi),
           1 / (0.028 * 2 * np.pi), 0.5, _INF, 1.0, _INF, 1.0),
}


def weighting(name, f_hz):
    """Magnitude of a human-vibration frequency weighting at f_hz (> 0)."""
    f = np.asarray(f_hz, dtype=float)
    f1, f2, f3, f4, q4, f5, q5, f6, q6 = _WEIGHTS[name]
    high_pass = np.sqrt(f**4 / (f**4 + f1**4))
    low_pass = np.sqrt(f2**4 / (f**4 + f2**4))
    transition = np.sqrt(
        f4**4 * q4**2 / (f**4 * q4**2 + f**2 * f4**2 * (1 - 2 * q4**2)
                         + f4**4 * q4**2)
    )
    if np.isfinite(f3):
        transition = transition * np.sqrt((f**2 + f3**2) / f3**2)
    step = 1.0
    if np.isfinite(f5):
        step = q6 / q5 * np.sqrt(
            (f**4 * q5**2 + f**2 * f5**2 * (1 - 2 * q5**2) + f5**4 * q5**2)
            / (f**4 * q6**2 + f**2 * f6**2 * (1 - 2 * q6**2) + f6**4 * q6**2)
        )
    return high_pass * low_pass * transition * step


# ISO 6897:1984, rms acceleration at 1/3-octave centres [m/s^2]
ISO6897_F = np.array([0.063, 0.08, 0.1, 0.125, 0.16, 0.2, 0.25, 0.315,
                      0.4, 0.5, 0.63, 0.8, 1.0])
ISO6897 = {
    "Perception, lower threshold": np.array(
        [.0126, .0114, .0103, .0092, .0083, .0075, .0069, .0061, .0055,
         .0049, .00445, .00398, .0036]),
    "Perception, average": np.array(
        [.0504, .0450, .0409, .0370, .0330, .0300, .0270, .0240, .0219,
         .0198, .0178, .0159, .0144]),
    "General-purpose buildings": np.array(
        [.0815, .0735, .0670, .0610, .0550, .0500, .0460, .0418, .0379,
         .0345, .0315, .0285, .0260]),
    "Offshore fixed structures": np.array(
        [.4890, .4410, .4000, .3660, .3300, .3000, .2760, .2500, .2280,
         .2070, .1890, .1670, .1560]),
}


def third_octave_rms(psd, f_hz, df):
    """RMS in the 13 ISO 6897 one-third-octave bands.

    RAFT lines are df wide, so each line's variance is shared between bands by
    overlap. The answer therefore does not depend on the frequency resolution,
    unlike comparing the rms of single RAFT lines with the curve.
    """
    centres = 10.0 ** (np.arange(-12, 1) / 10.0)  # exact 0.063 ... 1 Hz
    lo, hi = centres * 10**-0.05, centres * 10**0.05
    left, right = f_hz - df / 2, f_hz + df / 2
    overlap = np.clip(
        np.minimum(hi[:, None], right) - np.maximum(lo[:, None], left), 0, None
    )
    return np.sqrt(overlap @ psd)


# Response at one location
@dataclass
class PointResponse:
    """Complex amplitude spectra at one point, shape (sources, 3, nf).

    disp : x, y, z displacement amplitudes at the point [m]
    rot  : roll, pitch, yaw amplitudes [rad]
    """
    f_hz: np.ndarray
    df: float
    disp: np.ndarray
    rot: np.ndarray
    acc: np.ndarray = field(init=False)      # acceleration amplitudes
    acc_psd: np.ndarray = field(init=False)  # (3, nf) [(m/s^2)^2/Hz]
    rot_psd: np.ndarray = field(init=False)  # (3, nf) [deg^2/Hz]

    def __post_init__(self):
        w2 = (2 * np.pi * self.f_hz) ** 2
        self.acc = -w2 * self.disp
        self.acc_psd = 0.5 * np.sum(np.abs(self.acc) ** 2, axis=0) / self.df
        self.rot_psd = (0.5 * np.sum(np.abs(self.rot * 180 / np.pi) ** 2, axis=0)
                        / self.df)

    @classmethod
    def from_prp(cls, f_hz, df, translation, rotation, point_m):
        """Rigid-body transfer from the platform reference point to point_m."""
        arm = np.cross(np.moveaxis(rotation, 1, -1), np.asarray(point_m, float))
        return cls(f_hz, df, translation + np.moveaxis(arm, -1, 1), rotation)

    def weighted(self, psd, name):
        return psd * weighting(name, self.f_hz) ** 2

    def rms(self, psd):
        return float(np.sqrt(np.sum(psd) * self.df))

    def mpm(self, psd, duration_s=MAX_DURATION_H * 3600):
        """Rayleigh most probable maximum of a zero-mean narrow-band process."""
        m0 = np.sum(psd) * self.df
        m2 = np.sum(psd * self.f_hz**2) * self.df
        if m0 <= 0:
            return 0.0
        n = max(duration_s * np.sqrt(m2 / m0), np.e)
        return float(np.sqrt(2 * m0 * np.log(n)))


# KPI definitions
@dataclass
class KPI:
    id: str
    label: str
    thresholds: dict                    # name -> limit(s), strict to lenient
    components: tuple
    compute: callable                   # PointResponse -> (C,) values
    reference: str                      # threshold used for headline results
    valid_hz: tuple                     # applicable range stated by the source
    interpolate: tuple = None           # (lower, upper) for workability factor

    def __post_init__(self):
        self.names = list(self.thresholds)
        self.limits = np.array(
            [np.broadcast_to(v, len(self.components))
             for v in self.thresholds.values()], dtype=float)
        self.ref = self.names.index(self.reference)

    def ratios(self, values):
        """(..., C) values -> (..., T) worst component ratio per threshold."""
        return np.max(values[..., None, :] / self.limits, axis=-1)

    def workability_factor(self, values, lower, upper, k=1.0):
        """Linear loss of workability between two thresholds: 0 full, 1 none."""
        lo = k * self.limits[self.names.index(lower)]
        hi = k * self.limits[self.names.index(upper)]
        return np.max(np.clip((values - lo) / (hi - lo), 0, 1), axis=-1)


def _horizontal(r):
    return r.acc_psd[0] + r.acc_psd[1]


def _tilt(r):
    return r.rot_psd[0] + r.rot_psd[1]


def _iso2631(r, k_xy, k_z):
    """PSD of the ISO 2631 weighted and direction-combined acceleration."""
    return (k_xy**2 * r.weighted(_horizontal(r), "Wd")
            + k_z**2 * r.weighted(r.acc_psd[2], "Wk"))


def mii_per_minute(r, half_stance_m, cog_height_m):
    """Graham tipping interruptions per minute, summed over the four sides.

    Moment balance of a rigid person about the tipping edge, with accelerations
    at the person's centre of gravity. l is HALF the distance between the feet.
    """
    h, tip = cog_height_m, half_stance_m / cog_height_m
    w2 = (2 * np.pi * r.f_hz) ** 2
    roll, pitch = r.rot[:, 0], r.rot[:, 1]
    acc_x = r.acc[:, 0] - w2 * pitch * h
    acc_y = r.acc[:, 1] + w2 * roll * h
    acc_z = r.acc[:, 2]
    lateral = (
        acc_x - G * pitch - h / 3 * w2 * pitch,
        acc_y + G * roll + h / 3 * w2 * roll,
    )
    total = 0.0
    for force in lateral:
        for side in (1, -1):
            power = 0.5 * np.sum(np.abs(side * force - tip * acc_z) ** 2, axis=0)
            m0, m2 = power.sum(), (power * r.f_hz**2).sum()
            if m0 > 0:
                total += 60 * np.sqrt(m2 / m0) * np.exp(-(tip * G) ** 2 / (2 * m0))
    return total


def _standard_pair(kind):
    """KPIs that limit an acceleration level, for kind "rms" or "max"."""
    if kind == "rms":
        text, stat = "rms", PointResponse.rms
        band_gain = 1.0
    else:
        text, stat = f"{MAX_DURATION_H:g}-h max", PointResponse.mpm
        band_gain = max_gain(ISO6897_F)
    msdv_scale = (EXPOSURE_H * 3600) ** 0.5
    return [
        KPI(f"nordforsk_{kind}", f"Nordforsk, {text}",
            {   # vertical, horizontal [m/s^2], combined roll and pitch [deg]
                "Cruise liner": (0.02 * G, 0.03 * G, 2.0),
                "Transit passenger": (0.05 * G, 0.04 * G, 2.5),
                "Intellectual work": (0.10 * G, 0.05 * G, 3.0),
                "Heavy manual work": (0.15 * G, 0.07 * G, 4.0),
                "Light manual work": (0.20 * G, 0.10 * G, 6.0),
            }, ("vertical", "horizontal", "tilt"),
            lambda r: np.array([stat(r, r.acc_psd[2]), stat(r, _horizontal(r)),
                                stat(r, _tilt(r))]),
            "Transit passenger", (0.0, np.inf),
            ("Cruise liner", "Intellectual work")),
        KPI(f"iso2631_comfort_{kind}", f"ISO 2631 comfort, {text}",
            {"Perception": 0.015, "A little uncomfortable": 0.315,
             "Fairly uncomfortable": 0.5, "Uncomfortable": 0.8,
             "Very uncomfortable": 1.25, "Extremely uncomfortable": 2.0},
            ("a_w",), lambda r: np.array([stat(r, _iso2631(r, 1.0, 1.0))]),
            "A little uncomfortable", (0.5, 80.0),
            ("Perception", "Fairly uncomfortable")),
        KPI(f"iso6897_{kind}", f"ISO 6897, {text}", ISO6897,
            tuple(f"{f:g} Hz" for f in ISO6897_F),
            lambda r: band_gain * third_octave_rms(_horizontal(r), r.f_hz, r.df),
            "General-purpose buildings", (0.063, 1.0),
            ("Perception, average", "Offshore fixed structures")),
        # Velocity limits are the same criterion (v = 0.028 a), so not repeated.
        KPI(f"iso20283_{kind}", f"ISO 20283-5, {text}",
            {"Cabins": 0.125, "Offices": 0.161, "Bridge, control room": 0.179,
             "Workspaces": 0.214}, ("x", "y", "z"),
            lambda r: np.array([stat(r, r.weighted(s, "Wm")) for s in r.acc_psd]),
            "Workspaces", (1.0, 80.0)),
        KPI(f"abs_comf_{kind}", f"ABS comfort, {text}",
            {"COMF+": (0.0715, 30.0), "COMF": (0.0715, np.inf)}, ("a_w", "MSDV"),
            lambda r: np.array([
                stat(r, r.weighted(r.acc_psd.sum(axis=0), "Wm")),
                r.rms(r.weighted(r.acc_psd[2], "Wf")) * msdv_scale]),
            "COMF", (1.0, 80.0)),
    ]


def max_gain(f_hz):
    """Most probable maximum / rms for a narrow band around f_hz."""
    return np.sqrt(2 * np.log(MAX_DURATION_H * 3600 * np.asarray(f_hz)))


def build_kpis():
    """All KPIs. Edit limits here and in _standard_pair, nowhere else."""
    T = EXPOSURE_H * 3600.0
    levels = [k for pair in zip(_standard_pair("rms"), _standard_pair("max"))
              for k in pair]
    return levels + [   # doses and rates: no maximum exists for these
        KPI("iso2631_sickness", "ISO 2631 motion sickness",
            {"10 % vomiting": 10.0, "15 % vomiting": 15.0}, ("MSI %",),
            lambda r: np.array(
                [r.rms(r.weighted(r.acc_psd[2], "Wf")) * T**0.5 / 3.0]),
            "10 % vomiting", (0.1, 0.5)),
        KPI("iso2631_health_evdv", "ISO 2631 health (eVDV)",
            {"Potential risk": 8.5, "Likely risk": 17.0}, ("eVDV",),
            lambda r: np.array([1.4 * r.rms(_iso2631(r, 1.4, 1.0)) * T**0.25]),
            "Potential risk", (0.5, 80.0)),
        KPI("iso2631_health_rms", "ISO 2631 health (quadratic)",
            {"Potential risk": 73.48, "Likely risk": 146.97}, ("a_w T^0.5",),
            lambda r: np.array([r.rms(_iso2631(r, 1.4, 1.0)) * T**0.5]),
            "Potential risk", (0.5, 80.0)),
        KPI("mii", "Motion-induced interruptions",
            {"Possible": 0.1, "Probable": 0.5, "Serious": 1.5, "Severe": 3.0,
             "Extreme": 5.0}, ("MII/min",),
            lambda r: np.array([mii_per_minute(r, HALF_STANCE_M, COG_HEIGHT_M)]),
            "Possible", (0.0, np.inf)),
    ]


# ------------------------------- inputs -----------------------------------
def load_raster(path):
    """Retained sea states with their probability of all valid hours."""
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    hs = np.array([float(r["hs_center_m"]) for r in rows])
    tp = np.array([float(r["tp_center_s"]) for r in rows])
    p = np.array([float(r["retained_probability_of_all"]) for r in rows])
    count = np.array([int(r["retained_count"]) for r in rows])
    if not rows or np.any(p <= 0) or np.any(tp <= 0) or np.any(hs < 0):
        raise ValueError(f"Invalid sea states in {path}")
    meta = json.loads(path.with_name("metadata.json").read_text(encoding="utf-8"))
    if not np.isclose(p.sum(), count.sum() / int(meta["valid_paired_observations"]),
                      atol=1e-8):
        raise ValueError("Probabilities do not match retained counts / valid hours")
    return hs, tp, p


def grid_states():
    return np.array([
        (hs, tp) for tp in GRID_TP_S for hs in GRID_HS_M
        if hs <= MAX_STEEPNESS * 9.81 * tp**2 / (2 * np.pi)
    ]).T


# ------------------------------- stage 1: RAFT ----------------------------
def heading_shares():
    """Weights of WAVE_HEADINGS_DEG, summing to 1."""
    h = np.asarray(WAVE_HEADINGS_DEG, dtype=float)
    if HEADING_SHARES is not None:
        w = np.asarray(HEADING_SHARES, dtype=float)
        if w.shape != h.shape or np.any(w < 0) or w.sum() <= 0:
            raise ValueError("HEADING_SHARES needs one share >= 0 per heading")
    elif h.size == 1:
        w = np.ones(1)
    else:
        w = np.gradient(h)            # trapezoidal rule
        w[[0, -1]] /= 2
    return w / w.sum()


def run_raft(design, hs, tp, heading_deg, show_progress):
    import raft
    if MIN_FREQ_HZ is not None:
        design["settings"]["min_freq"] = MIN_FREQ_HZ
    design["settings"]["max_freq"] = MAX_FREQ_HZ
    if HYDRO == "mcf":
        for member in design["platform"]["members"]:
            if str(member["shape"]).startswith("circ"):
                member["MCF"] = True
    elif HYDRO != "yaml":
        raise ValueError(f"Unknown HYDRO option {HYDRO!r}")
    design["cases"]["keys"] = CASE_KEYS
    # RAFT applies no rotor loads when parked, so wind speed has no effect; zero
    # also avoids a crash in saveTurbineOutputs of RAFT 2.0.4.
    design["cases"]["data"] = [
        [0.0, 0.0, 0.0, "parked", 0.0, "JONSWAP", float(t), float(h),
         float(heading_deg)] for h, t in zip(hs, tp)
    ]
    # RAFT writes mesh files, so parallel runs each need their own folder.
    home = os.getcwd()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as scratch:
        os.chdir(scratch)
        try:
            model = raft.Model(design)
            model.analyzeUnloaded()
            accepted = inspect.signature(model.analyzeCases).parameters
            options = {"progress": show_progress,   # only in some RAFT versions
                       "meshDir": os.path.join(scratch, "BEM")}
            model.analyzeCases(display=0, **{
                k: v for k, v in options.items() if k in accepted})
        finally:
            os.chdir(home)
    metrics = [model.results["case_metrics"][i][0] for i in range(len(hs))]

    def stack(names, scale=1.0):
        return np.array([[np.atleast_2d(m[f"{n}_RA"]) for n in names]
                         for m in metrics]).swapaxes(1, 2) * scale

    translation = stack(("surge", "sway", "heave"))             # case,src,3,f
    rotation = stack(("roll", "pitch", "yaw"), np.pi / 180)
    f_hz = np.asarray(model.results["freq_rad"]) / (2 * np.pi)
    hub = np.asarray(model.fowtList[0].rotorList[0].nodeList[0].r0[:3], float)

    # The nacelle is evaluated as a rigid-body point; verify against RAFT.
    raft_rms = np.array([[m[f"A{a}RNA_std"][0] for a in "xyz"] for m in metrics])
    own_rms = np.array([
        [r.rms(psd) for psd in r.acc_psd] for r in (
            PointResponse.from_prp(f_hz, f_hz[1] - f_hz[0], t, q, hub)
            for t, q in zip(translation, rotation))])
    error = np.max(np.abs(own_rms - raft_rms)) / max(raft_rms.max(), 1e-12)
    print(f"Heading {heading_deg:g} deg, nacelle rms vs RAFT AxRNA/AyRNA/AzRNA: max difference {error:.2e}")
    if error > 0.02:
        raise RuntimeError("Nacelle is not a rigid-body point of this model "
                           "(flexible tower?); use RAFT hub spectra instead")
    return dict(f_hz=f_hz, translation=translation, rotation=rotation, hub=hub)


def heading_dir(out_dir, heading_deg):
    return out_dir / f"wave_heading_{heading_deg:02g}deg"


def cache_state(name, hs, tp, yaml_path, out_dir, heading_deg):
    """Cache file, the key it must have, and whether it is valid."""
    parts = [Path(yaml_path).read_text(encoding="utf-8"), MAX_FREQ_HZ, HYDRO,
             heading_deg, list(hs), list(tp)]
    if MIN_FREQ_HZ is not None:
        parts.append(MIN_FREQ_HZ)
    key = hashlib.sha256(json.dumps(parts).encode()).hexdigest()
    cache = heading_dir(out_dir, heading_deg) / f"spectra_{name}.npz"
    valid = False
    if cache.is_file():
        with np.load(cache) as data:
            valid = str(data["key"]) == key
    return cache, key, valid


def run_job(name, hs, tp, yaml_path, out_dir, heading_deg, show_progress):
    """One heading and one set of sea states; saved as soon as it is done."""
    cache, key, _ = cache_state(name, hs, tp, yaml_path, out_dir, heading_deg)
    design = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8"))
    data = run_raft(design, hs, tp, heading_deg, show_progress)
    np.savez_compressed(cache, key=key, **data)
    return name, heading_deg


def run_missing(sets, yaml_path, out_dir, rerun):
    """Run RAFT for every heading and sea-state set without a valid cache."""
    jobs = [(name, hs, tp, yaml_path, out_dir, heading)
            for name, (hs, tp) in sets.items() for heading in WAVE_HEADINGS_DEG
            if rerun or not cache_state(name, hs, tp, yaml_path, out_dir, heading)[2]]
    if not jobs:
        print("Using cached RAFT spectra for all headings")
        return
    workers = min(WORKERS or os.cpu_count() or 1, len(jobs))
    print(f"Running RAFT: {len(jobs)} runs, {sum(len(j[1]) for j in jobs)} sea "
          f"states in total, {workers} at a time ...", flush=True)
    if workers == 1:
        with tqdm(total=len(jobs), desc="RAFT runs", unit="run") as progress:
            for job in jobs:
                name, heading = run_job(*job, True)
                progress.set_postfix_str(f"{name}, {heading:g} deg")
                progress.update(1)
        return
    with ProcessPoolExecutor(workers) as pool:
        running = [pool.submit(run_job, *job, False) for job in jobs]
        with tqdm(total=len(running), desc="RAFT runs", unit="run") as progress:
            for future in as_completed(running):
                name, heading = future.result()
                progress.set_postfix_str(f"{name}, {heading:g} deg")
                progress.update(1)


def load_spectra(name, hs, tp, yaml_path, out_dir, heading_deg):
    cache, _, valid = cache_state(name, hs, tp, yaml_path, out_dir, heading_deg)
    if not valid:
        raise RuntimeError(f"No valid RAFT spectra in {cache}")
    with np.load(cache) as data:
        return dict(data)


# ------------------------------- stage 2: KPIs ----------------------------
def evaluate(data, kpis):
    """{location: ({kpi id: (cases, components)}, [PointResponse])}"""
    f, df = data["f_hz"], float(data["f_hz"][1] - data["f_hz"][0])
    out = {}
    for location, point in {"nacelle": data["hub"], **LOCATIONS}.items():
        responses = [PointResponse.from_prp(f, df, t, q, point)
                     for t, q in zip(data["translation"], data["rotation"])]
        out[location] = (
            {k.id: np.array([k.compute(r) for r in responses]) for k in kpis},
            responses)
    return out


def write_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def weighted_percentile(x, p, q):
    order = np.argsort(x)
    return float(x[order][np.searchsorted(np.cumsum(p[order]) / p.sum(), q)])


def factor_hours(kpi, values, p):
    """Non-workable hours per year, shape (thresholds, factors)."""
    ratio = kpi.ratios(values)
    return np.array([[HOURS_PER_YEAR * p[ratio[:, t] >= k].sum()
                      for k in LIMIT_FACTORS] for t in range(len(kpi.names))])


def write_tables(out_dir, kpis, results, hs, tp, p):
    hours, summary, cases = [], [], []
    for location, (values, responses) in results.items():
        accel = np.array([r.acc_psd.sum(axis=0) for r in responses])
        f = responses[0].f_hz
        for kpi in kpis:
            v = values[kpi.id]
            ratio = kpi.ratios(v)
            for name, row in zip(kpi.names, factor_hours(kpi, v, p)):
                hours.append([location, kpi.id, name, *np.round(row, 1)])
            inside = (f >= kpi.valid_hz[0]) & (f <= kpi.valid_hz[1])
            share = p @ (accel[:, inside].sum(1) / accel.sum(1)) / p.sum()
            r = ratio[:, kpi.ref]
            loss = ["", "", ""]
            if kpi.interpolate:
                lo, hi = kpi.interpolate
                loss = [round(HOURS_PER_YEAR * float(
                    p @ kpi.workability_factor(v, a, b)), 1)
                    for a, b in ((lo, hi), (lo, kpi.reference), (kpi.reference, hi))]
            worst = int(np.argmax(r))
            summary.append([
                location, kpi.id, kpi.reference, round(float(r.max()), 4),
                hs[worst], tp[worst],
                *(round(weighted_percentile(r, p, q), 4) for q in (.5, .9, .99)),
                *loss, round(100 * float(share), 1)])
            for i in range(len(hs)):
                c = int(np.argmax(v[i] / kpi.limits[kpi.ref]))
                cases.append([i + 1, hs[i], tp[i], p[i], location, kpi.id,
                              kpi.components[c], f"{v[i, c]:.6g}",
                              f"{r[i]:.6g}"])
    write_csv(out_dir / "kpi_hours_by_factor.csv",
              ["location", "kpi", "threshold",
               *(f"nonworkable_h_per_year_factor_{k:g}" for k in LIMIT_FACTORS)],
              hours)
    write_csv(out_dir / "kpi_summary.csv",
              ["location", "kpi", "reference_threshold",
               "max_ratio_to_limit", "worst_hs_m", "worst_tp_s",
               "ratio_p50", "ratio_p90", "ratio_p99",
               "workability_factor_loss_h_default", "loss_h_study1",
               "loss_h_study2", "accel_variance_inside_kpi_range_pct"], summary)
    write_csv(out_dir / "kpi_per_sea_state.csv",
              ["case", "hs_m", "tp_s", "probability", "location", "kpi",
               "governing_component", "value", "ratio_to_reference_limit"], cases)
    f = next(iter(results.values()))[1][0].f_hz
    rows = []
    for location, (_, responses) in results.items():
        mean = np.tensordot(p / p.sum(),
                            np.array([r.acc_psd for r in responses]), axes=1)
        rows += [[location, f"{f[j]:.4f}", *(f"{x:.6g}" for x in mean[:, j])]
                 for j in range(f.size)]
    write_csv(out_dir / "mean_acceleration_spectra.csv",
              ["location", "frequency_hz", "psd_x", "psd_y", "psd_z"], rows)


def write_extremes(out_dir, data, results, hs, tp, p):
    """Most probable maximum, Tz and upcrossings of accelerations and motions."""
    seconds = MAX_DURATION_H * 3600
    rows = []
    platform = results["platform"][1] if "platform" in results else None
    for i in range(len(hs)):
        signals = {}
        for location, (_, responses) in results.items():
            r = responses[i]
            for axis, psd in zip("xyz", r.acc_psd):
                signals[f"{location} acceleration {axis}", "m/s^2"] = r, psd
            signals[f"{location} acceleration horizontal", "m/s^2"] = r, _horizontal(r)
        if platform:
            r = platform[i]
            w4 = (2 * np.pi * r.f_hz) ** 4
            for name, psd in zip(("surge", "sway", "heave"), r.acc_psd / w4):
                signals[f"platform {name}", "m"] = r, psd
            for name, psd in zip(("roll", "pitch", "yaw"), r.rot_psd):
                signals[f"platform {name}", "deg"] = r, psd
                signals[f"platform {name} acceleration", "deg/s^2"] = r, psd * w4
        for (name, unit), (r, psd) in signals.items():
            rms = r.rms(psd)
            if rms < 1e-9:        # not excited, e.g. sway in head waves
                continue
            tz = rms / np.sqrt(np.sum(psd * r.f_hz**2) * r.df)
            rows.append([i + 1, hs[i], tp[i], p[i], name, unit, f"{rms:.5g}",
                         f"{r.mpm(psd):.5g}", f"{tz:.4g}", f"{seconds / tz:.0f}"])
    write_csv(out_dir / "extremes_max.csv",
              ["case", "hs_m", "tp_s", "probability", "signal", "unit", "rms",
               f"most_probable_max_{MAX_DURATION_H:g}h", "tz_s",
               "zero_upcrossings"], rows)


def write_kpi_cases(out_dir, kpis, results, p):
    by_id = {k.id: k for k in kpis}
    rows, failures = [], {}
    print("\nNon-workable hours per year within the represented sea states "
          f"({HOURS_PER_YEAR * p.sum():,.0f} h):")
    for name, criteria in KPI_CASES.items():
        failed = np.zeros(p.size, dtype=bool)
        for location, kpi_id, threshold, k in criteria:
            kpi = by_id[kpi_id]
            ratio = kpi.ratios(results[location][0][kpi_id])
            failed |= ratio[:, kpi.names.index(threshold)] >= k
        failures[name] = failed
        lost = HOURS_PER_YEAR * p[failed].sum()
        excluded = HOURS_PER_YEAR * (1 - p.sum())
        rows.append([name, round(lost, 1), round(100 * p[failed].sum() / p.sum(), 2),
                     round(excluded, 1), round(lost + excluded, 1)])
        print(f"  {name:<38}{lost:8,.0f} h  ({100 * p[failed].sum() / p.sum():.1f} %)")
    write_csv(out_dir / "kpi_cases.csv",
              ["kpi_case", "nonworkable_motion_h", "pct_of_represented_hours",
               "excluded_by_preprocessing_h", "motion_plus_excluded_h"], rows)
    return failures


def limiting_hs(ratio, hs, tp):
    """Hs where the ratio reaches 1 per Tp; NaN if not reached on the grid."""
    out = []
    for period in GRID_TP_S:
        pick = tp == period
        h, r = np.r_[0.0, hs[pick]], np.r_[0.0, ratio[pick]]
        above = np.flatnonzero(r >= 1)
        i = above[0] if above.size else None
        out.append(np.nan if i is None else
                   h[i-1] + (1 - r[i-1]) * (h[i] - h[i-1]) / (r[i] - r[i-1]))
    return np.array(out)


def write_limiting_hs(out_dir, kpis, results, hs, tp):
    rows = []
    for location, (values, _) in results.items():
        for kpi in kpis:
            ratio = kpi.ratios(values[kpi.id])
            for t, name in enumerate(kpi.names):
                limit = limiting_hs(ratio[:, t], hs, tp)
                rows.append([location, kpi.id, name,
                             *("" if np.isnan(x) else round(x, 2) for x in limit)])
    write_csv(out_dir / "kpi_limiting_hs.csv",
              ["location", "kpi", "threshold",
               *(f"hs_limit_m_tp_{t:g}s" for t in GRID_TP_S)], rows)


# ------------------------------- figures ----------------------------------
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
INK, MUTED = "#191919", "#666666"
PLOT_KPIS = ["nordforsk", "iso2631_comfort", "iso6897", "iso20283", "abs_comf"]
KINDS = (("max", "-"), ("rms", "--"))     # drawn solid and dashed
WIDTHS = [6.0, 4.6, 3.4, 2.2, 1.1]        # RAOs nearly coincide, so nest them


def standard_handles(kpis):
    """One colour per standard, line style for maximum or rms."""
    by_id = {k.id: k for k in kpis}
    return [Line2D([], [], color=c, linewidth=2, label="{}: {}".format(
        by_id[f"{n}_max"].label.split(",")[0], by_id[f"{n}_max"].reference))
        for n, c in zip(PLOT_KPIS, COLORS)] + [
        Line2D([], [], color=INK, linewidth=1.5, linestyle=s, label=(
            "rms" if kind == "rms" else f"{MAX_DURATION_H:g}-hour maximum"))
        for kind, s in KINDS]


def style(axis, **labels):
    axis.set(**labels)
    axis.grid(color="#e6e6e6", linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    axis.tick_params(colors=MUTED)


def save(fig, path, note):
    if note:
        fig.supxlabel(note, fontsize=9, color=MUTED)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_exceedance(out_dir, kpis, results, p, note):
    fig, axes = plt.subplots(1, len(results), figsize=(6.2 * len(results), 4.8),
                             sharey=True, squeeze=False, layout="constrained")
    for axis, (location, (values, _)) in zip(axes[0], results.items()):
        for name, color in zip(PLOT_KPIS, COLORS):
            for kind, dash in KINDS:
                kpi = next(k for k in kpis if k.id == f"{name}_{kind}")
                r = kpi.ratios(values[kpi.id])[:, kpi.ref]
                order = np.argsort(r)[::-1]
                x = np.r_[r[order[0]], r[order], 0]
                hours = HOURS_PER_YEAR * np.r_[1e-9, np.cumsum(p[order]), p.sum()]
                axis.step(x, hours, where="post", color=color, linestyle=dash,
                          linewidth=2 if kind == "max" else 1.4)
        axis.axvline(1, color=INK, linewidth=1, linestyle="--")
        style(axis, xlabel="Response / limit  (= limit factor k)", yscale="log",
              xlim=(0, None), ylim=(1, 1e4), title=location.capitalize())
    axes[0][0].set_ylabel("Non-workable hours per year")
    fig.legend(handles=standard_handles(kpis), loc="outside upper center",
               ncols=3, frameon=False, fontsize=9)
    save(fig, out_dir / "fig1_exceedance.png", note)


def plot_factors(out_dir, kpis, results, p, note):
    values = results["nacelle"][0]
    table = np.array([factor_hours(k, values[k.id], p)[k.ref] for k in kpis])
    total = HOURS_PER_YEAR * p.sum()
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "blue", ["#ffffff", "#257de0"])
    fig, axis = plt.subplots(figsize=(9.5, 7), layout="constrained")
    axis.imshow(table / total, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for (i, j), h in np.ndenumerate(table):
        axis.text(j, i, f"{h:,.0f}", ha="center", va="center", color=INK)
    axis.set_xticks(range(len(LIMIT_FACTORS)), [f"{k:g}" for k in LIMIT_FACTORS])
    axis.set_yticks(range(len(kpis)), [f"{k.label}: {k.reference}" for k in kpis])
    axis.set(xlabel="Limit factor k (stricter to the right)",
             title=f"Nacelle: non-workable hours per year, of {total:,.0f} h")
    axis.spines[:].set_visible(False)
    axis.tick_params(length=0)
    save(fig, out_dir / "fig2_factor_table.png", note)


def plot_frequency(out_dir, results, hs, tp, note):
    responses = results["nacelle"][1]
    kpi = next(k for k in build_kpis() if k.id == "iso6897_rms")
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.4, 4.8),
                                      layout="constrained")
    for name, curve in ISO6897.items():
        left.plot(ISO6897_F, curve, color=MUTED, linewidth=1.2, linestyle="--")
        left.text(1.04, curve[-1], name, color=MUTED, fontsize=8, va="center")
    for period, color in zip((5.0, 8.0, 12.0), COLORS):
        hits = np.flatnonzero((tp == period) & (hs == HS_CUTOFF_M))
        if hits.size:
            bands = kpi.compute(responses[hits[0]])
            left.plot(ISO6897_F, bands, color=color, linewidth=2, marker="o",
                      markersize=5, label=f"Tp = {period:g} s")
    style(left, xscale="log", yscale="log", ylim=(1e-3, 2), xlim=(0.058, 1.08),
          xlabel="Frequency (Hz)", ylabel="Horizontal acceleration, rms (m/s²)",
          title=f"Nacelle, 1/3-octave bands at Hs = {HS_CUTOFF_M:g} m")
    left.legend(frameon=False, loc="upper right", ncols=3)
    f = np.geomspace(0.02, 2, 300)
    labels = {"Wd": "Wd, horizontal comfort", "Wk": "Wk, vertical comfort",
              "Wf": "Wf, motion sickness", "Wm": "Wm, ship habitability"}
    for (name, label), color in zip(labels.items(), COLORS):
        right.plot(f, weighting(name, f), color=color, linewidth=2, label=label)
    right.axvspan(1 / 15, 1 / 4, color="#efefef", zorder=0)
    right.text(np.sqrt(1 / 60), 1.08, "waves, 4 to 15 s", ha="center",
               fontsize=8, color=MUTED)
    style(right, xscale="log", ylim=(0, 1.4), xlabel="Frequency (Hz)",
          ylabel="Weight on acceleration", title="Frequency weighting used by each KPI")
    right.legend(frameon=False, loc="upper left", fontsize=9, ncols=2)
    for axis, ticks in ((left, (.063, .125, .25, .5, 1)),
                        (right, (.02, .05, .1, .2, .5, 1, 2))):
        axis.set_xticks(ticks, [f"{t:g}" for t in ticks])
        axis.minorticks_off()
    save(fig, out_dir / "fig3_frequency.png", note)


def plot_limiting_hs(out_dir, kpis, results, hs, tp, note):
    fig, axis = plt.subplots(figsize=(8, 5), layout="constrained")
    for name, color in zip(PLOT_KPIS, COLORS):
        for kind, dash in KINDS:
            kpi = next(k for k in kpis if k.id == f"{name}_{kind}")
            ratio = kpi.ratios(results["nacelle"][0][kpi.id])[:, kpi.ref]
            axis.plot(GRID_TP_S, limiting_hs(ratio, hs, tp), color=color,
                      linestyle=dash, linewidth=2, marker="o", markersize=5)
    axis.axhline(HS_CUTOFF_M, color=INK, linewidth=1, linestyle="--")
    axis.text(GRID_TP_S[0], HS_CUTOFF_M + 0.1, "input data cut-off",
              ha="left", fontsize=9, color=INK)
    t = np.linspace(GRID_TP_S[0], 10, 60)
    steep = MAX_STEEPNESS * 9.81 * t**2 / (2 * np.pi)
    axis.fill_between(t, steep, max(GRID_HS_M), color="#efefef", zorder=0)
    axis.text(4.2, 7.3, "too steep", fontsize=9, color=MUTED)
    style(axis, xlabel="Peak period Tp (s)", ylabel="Hs at which limit is reached (m)",
          ylim=(0, max(GRID_HS_M)), xlim=(GRID_TP_S[0] - .2, GRID_TP_S[-1] + .2),
          title="Nacelle: sea state where each KPI bites (factor 1)")
    fig.legend(handles=standard_handles(kpis), loc="outside lower center",
               ncols=2, frameon=False, fontsize=9,
               title="No line: limit not reached on this grid")
    save(fig, out_dir / "fig4_limiting_hs.png", note)


def jonswap_per_hz(f, hs, tp):
    """Same spectrum and default peak factor as RAFT (IEC 61400-3) [m^2/Hz]."""
    ratio = tp / np.sqrt(hs)
    gamma = 5.0 if ratio <= 3.6 else 1.0 if ratio >= 5 else np.exp(5.75 - 1.15 * ratio)
    q = (tp * f) ** -4.0
    sigma = np.where(f <= 1 / tp, 0.07, 0.09)
    return ((1 - 0.287 * np.log(gamma)) * 0.3125 * hs**2 * q / f
            * np.exp(-1.25 * q)
            * gamma ** np.exp(-0.5 * ((f * tp - 1) / sigma) ** 2))


def rao(amplitude, f, df, hs, tp):
    """|response| per metre wave amplitude, blank where there is no wave energy."""
    s = jonswap_per_hz(f, hs, tp)
    ok = s > MIN_WAVE_ENERGY * s.max()
    out = np.full(f.size, np.nan)
    out[ok] = np.abs(amplitude[ok]) / np.sqrt(2 * s[ok] * df)
    return out


def finish(fig, path, title, note, handles, ncols):
    fig.suptitle(title, fontsize=13)
    fig.legend(handles=handles, loc="outside lower center", ncols=ncols,
               frameon=False, fontsize=9)
    if note:
        fig.text(0.995, 0.995, note, ha="right", va="top", fontsize=8, color=MUTED)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def case_handles(cases, hs, tp, p, score):
    return [Line2D([], [], color=c, linewidth=2, label=(
        f"{n}: Hs {hs[i]:.2f} m, Tp {tp[i]:.1f} s, "
        f"{p[i] * HOURS_PER_YEAR:.1f} h/yr, worst ratio {score[i]:.2f}"))
        for n, (i, c) in enumerate(zip(cases, COLORS), start=1)]


def plot_accelerations(path, title, note, cases, responses, hs, tp, p, score, kpis):
    """Rows: horizontal, vertical. Columns: RAO, PSD, cumulative rms."""
    nordforsk = next(k for k in kpis if k.id == "nordforsk_rms")
    longest = f"{MAX_DURATION_H:g}-h maximum"
    limit = dict(zip(("vertical", "horizontal"),
                     nordforsk.limits[nordforsk.names.index("Transit passenger")]))
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), layout="constrained")
    for row, name in zip(axes, ("horizontal", "vertical")):
        gain = []
        for i, color, width in zip(cases, COLORS, WIDTHS):
            r = responses[i]
            pick = slice(0, 2) if name == "horizontal" else slice(2, 3)
            psd = r.acc_psd[pick].sum(axis=0)
            amplitude = np.sqrt(np.sum(np.abs(r.acc[:, pick]) ** 2, axis=(0, 1)))
            row[0].plot(r.f_hz, rao(amplitude, r.f_hz, r.df, hs[i], tp[i]),
                        color=color, linewidth=width)
            row[1].plot(r.f_hz, psd, color=color, linewidth=1.8)
            rms = np.sqrt(np.cumsum(psd) * r.df)
            row[2].plot(r.f_hz, rms, color=color, linewidth=1.8)
            gain.append(r.mpm(psd) / rms[-1])
            if name == "horizontal":
                centres = 10.0 ** (np.arange(-12, 1) / 10)
                band = centres * (10**0.05 - 10**-0.05)
                row[1].plot(centres, third_octave_rms(psd, r.f_hz, r.df) ** 2 / band,
                            "o", color=color, markersize=5, markeredgecolor="white",
                            markeredgewidth=0.7)
        if name == "horizontal":
            band = ISO6897_F * (10**0.05 - 10**-0.05)
            for curve, text in (("General-purpose buildings", "ISO 6897 general buildings"),
                                ("Offshore fixed structures", "ISO 6897 offshore fixed")):
                level = ISO6897[curve] ** 2 / band
                row[1].plot(ISO6897_F, level, color=INK, linewidth=1)
                row[1].plot(ISO6897_F, level / max_gain(ISO6897_F) ** 2, color=INK,
                            linewidth=1, linestyle="--")
                row[1].text(0.395, 2.2 * np.interp(0.395, ISO6897_F, level), text,
                            fontsize=8, color=INK, ha="right")
        top = limit[name]
        row[2].axhline(top, color=INK, linewidth=1)
        row[2].text(0.395, top * 1.015, f"Nordforsk transit, rms ({top / G:.2f} g)",
                    ha="right", va="bottom", fontsize=8, color=INK)
        lo, hi = top / max(gain), top / min(gain)
        row[2].axhspan(lo, hi, color="#bdbdbd", linewidth=1.5)
        row[2].text(0.005, hi * 1.03, f"same limit for the {longest}",
                    ha="left", va="bottom", fontsize=8, color=INK)
        style(row[0], ylabel="RAO [(m/s²)/m]", ylim=(0, None),
                 title=f"{name.capitalize()} acceleration RAO")
        style(row[1], ylabel="PSD [(m/s²)²/Hz]", yscale="log",
                 ylim=(1e-5, 100 if name == "horizontal" else 10),
                 title=f"{name.capitalize()} acceleration PSD")
        style(row[2], ylabel="Cumulative rms [m/s²]", ylim=(0, top * 1.12),
                 title=f"{name.capitalize()} rms, summed up to f")
        for axis in row:
            axis.set(xlabel="Frequency [Hz]", xlim=(0, 0.4))
    handles = case_handles(cases, hs, tp, p, score) + [
        Line2D([], [], color=MUTED, marker="o", linestyle="",
               label="1/3-octave mean PSD: a dot above a line is a breach"),
        Line2D([], [], color=INK, linewidth=1, label="ISO 6897 limit on the rms"),
        Line2D([], [], color=INK, linewidth=1, linestyle="--",
               label=f"ISO 6897 limit on the {longest}")]
    finish(fig, path, title, note, handles, 2)


def plot_motions(path, title, note, cases, data, hs, tp, p, score):
    """RAO (upper row of a block) and PSD (lower) of every excited motion."""
    f, df = data["f_hz"], float(data["f_hz"][1] - data["f_hz"][0])
    dofs = [(name, data["translation"][:, :, j], "m")
            for j, name in enumerate(("Surge", "Sway", "Heave"))]
    dofs += [(name, data["rotation"][:, :, j] * 180 / np.pi, "deg")
             for j, name in enumerate(("Roll", "Pitch", "Yaw"))]

    def size(x):
        return np.sqrt(np.max(np.sum(np.abs(x[cases]) ** 2, axis=(1, 2))))

    # Motions that a heading does not excite (e.g. sway at 0 deg) are left out.
    largest = {unit: max(size(x) for _, x, u in dofs if u == unit)
               for unit in ("m", "deg")}
    dofs = [d for d in dofs if size(d[1]) > 1e-3 * largest[d[2]]]
    blocks = -(-len(dofs) // 3)
    fig, axes = plt.subplots(2 * blocks, 3, figsize=(15, 7.4 * blocks + 0.6),
                             squeeze=False, layout="constrained")
    for axis in axes.flat:
        axis.set_visible(False)
    for n, (name, x, unit) in enumerate(dofs):
        column = axes[2 * (n // 3): 2 * (n // 3) + 2, n % 3]
        for i, color, width in zip(cases, COLORS, WIDTHS):
            power = np.sum(np.abs(x[i]) ** 2, axis=0)
            column[0].plot(f, rao(np.sqrt(power), f, df, hs[i], tp[i]),
                           color=color, linewidth=width)
            column[1].plot(f, 0.5 * power / df, color=color, linewidth=1.8)
        style(column[0], title=f"{name} RAO", ylabel=f"RAO [{unit}/m]")
        style(column[1], title=f"{name} PSD", ylabel=f"PSD [{unit}²/Hz]")
        top = 10 ** np.ceil(np.log10(max(line.get_ydata().max()
                                         for line in column[1].lines)))
        column[0].set_ylim(0, None)
        column[1].set(yscale="log", ylim=(top * 1e-6, top))
        for axis in column:
            axis.set_visible(True)
            axis.set(xlabel="Frequency [Hz]", xlim=(0, 0.3))
    finish(fig, path, title, note, case_handles(cases, hs, tp, p, score), 2)


def edges(centres):
    """Cell edges halfway between bin centres."""
    mid = (centres[1:] + centres[:-1]) / 2
    return np.r_[2 * centres[0] - mid[0], mid, 2 * centres[-1] - mid[-1]]


class SeaStateGrid:
    def __init__(self, hs, tp):
        self.hs, self.row = np.unique(hs, return_inverse=True)
        self.tp, self.col = np.unique(tp, return_inverse=True)
        if min(self.hs.size, self.tp.size) < 2:
            raise ValueError("A map needs at least two Hs and two Tp bins")

    def __call__(self, values):
        grid = np.full((self.hs.size, self.tp.size), np.nan)
        grid[self.row, self.col] = values
        return np.ma.masked_invalid(grid)

    def cells(self, axis, values, **kw):
        """One cell per simulated case, so isolated edge cases stay visible."""
        mesh = axis.pcolormesh(edges(self.tp), edges(self.hs), self(values), **kw)
        axis.set(xlabel="Tp [s]", ylabel="Hs [m]")
        axis.spines[["top", "right"]].set_visible(False)
        return mesh

    def line(self, axis, values, levels, **kw):
        """Contours, only for levels crossed inside the data; returns those."""
        hit = [k for k in levels if values.min() < k <= values.max()]
        if hit:
            kw["contours"] = axis.contour(self.tp, self.hs, self(values), hit, **kw)
        return hit, kw.get("contours")


def plot_overview(path, note, kind_text, grid, ratios, hs, tp, p, common, critical):
    """Occurrence as colour, one black line per limit, chosen cases numbered."""
    fig, axis = plt.subplots(figsize=(11, 7), layout="constrained")
    blues = LinearSegmentedColormap.from_list("blues", ["#eef5fd", "#257de0"])
    mesh = grid.cells(axis, p * HOURS_PER_YEAR, cmap=blues)
    fig.colorbar(mesh, ax=axis, label="Hours per year")
    handles, missed = [], []
    for (_, _, label, dash), ratio in zip(MAP_LIMITS, ratios.T):
        hit, _ = grid.line(axis, ratio, [1.0], colors="black", linewidths=1.1,
                           linestyles=[dash])
        if hit:
            handles.append(Line2D([], [], color="black", linewidth=1.1,
                                  linestyle=dash, label=label))
        else:
            missed.append(f"{label} (max {ratio.max():.2f})")
    for cases, marker, face, ink, label in (
            (common, "o", "white", INK, "most common"),
            (critical, "s", INK, "white", "most critical")):
        shift = 0.12 * np.diff(grid.tp).min() * (1 if marker == "s" else -1)
        for n, i in enumerate(cases, start=1):
            axis.plot(tp[i] + shift, hs[i], marker, color=face, markeredgecolor=INK,
                      markersize=13)
            axis.text(tp[i] + shift, hs[i], str(n), color=ink, ha="center",
                      va="center_baseline", fontsize=8)
        handles.append(Line2D([], [], marker=marker, color=face, linestyle="",
                              markeredgecolor=INK, markersize=9, label=label))
    if missed:
        axis.set_xlabel("Tp [s]\n\nNot reached by any case (highest response / limit):\n"
                        + "\n".join(", ".join(missed[j:j + 3]) for j in range(0, len(missed), 3)),
                        fontsize=9)
    finish(fig, path, f"{MAP_LOCATION.capitalize()}: how often each sea state occurs "
           f"and where each limit is hit, {kind_text}", note, handles, 3)


def plot_utilisation(path, note, kind_text, grid, ratios):
    """One panel per limit; black line = limit, grey lines = reduced limits."""
    cmap = LinearSegmentedColormap.from_list(
        "util", ["#257de0", "#f2f2f2", "#ec4647"])
    norm = TwoSlopeNorm(vmin=0, vcenter=1, vmax=2)
    fig, axes = plt.subplots(2, 4, figsize=(18, 8.5), layout="constrained",
                             sharex=True, sharey=True)
    for axis, (_, _, label, _), ratio in zip(axes.flat, MAP_LIMITS, ratios.T):
        mesh = grid.cells(axis, ratio, cmap=cmap, norm=norm)
        _, lines = grid.line(axis, ratio, FACTOR_LINES, colors=INK,
                             linewidths=0.6, linestyles="--")
        if lines is not None:
            axis.clabel(lines, fmt=lambda k: f"{k:g}", fontsize=8)
        grid.line(axis, ratio, [1.0], colors="black", linewidths=1.4)
        axis.set_title(f"{label}\nhighest ratio {ratio.max():.2f}", fontsize=10)
    fig.colorbar(mesh, ax=axes, label="Response / limit (above 1 fails)",
                 extend="max", shrink=0.8)
    finish(fig, path, f"{MAP_LOCATION.capitalize()}: {kind_text} / limit for every case",
           note, [Line2D([], [], color="black", linewidth=1.4, label="limit reached"),
                  Line2D([], [], color=INK, linewidth=0.6, linestyle="--",
                         label="limit multiplied by the number on the line")], 2)


def plot_cases_and_maps(out_dir, kpis, data, results, hs, tp, p, note):
    """Most common / critical cases and the Hs-Tp maps, for maximum and rms."""
    by_id = {k.id: k for k in kpis}
    values, responses = results[MAP_LOCATION]

    def ratios_for(kind):
        out = []
        for template, threshold, *_ in MAP_LIMITS:
            kpi = by_id[template.format(kind)]
            out.append(kpi.ratios(values[kpi.id])[:, kpi.names.index(threshold)])
        return np.column_stack(out)

    ratios = ratios_for("max")
    score = ratios.max(axis=1)
    common = np.argsort(-p, kind="stable")[:N_CASES]
    critical = np.argsort(-score, kind="stable")[:N_CASES]
    rows = []
    for group, cases in (("most_common", common), ("most_critical", critical)):
        title = group.replace("_", " ").capitalize()
        plot_accelerations(out_dir / f"fig5_{group}_acceleration.png",
                           f"{title} cases: {MAP_LOCATION} acceleration and limits",
                           note, cases, responses, hs, tp, p, score, kpis)
        plot_motions(out_dir / f"fig6_{group}_motion.png",
                     f"{title} cases: platform motions", note, cases, data,
                     hs, tp, p, score)
        for n, i in enumerate(cases, start=1):
            rows.append([group, n, i + 1, hs[i], tp[i],
                         round(p[i] * HOURS_PER_YEAR, 2),
                         MAP_LIMITS[int(np.argmax(ratios[i]))][2],
                         *np.round(ratios[i], 4)])
    write_csv(out_dir / "selected_cases.csv",
              ["group", "rank", "case", "hs_m", "tp_s", "hours_per_year",
               "governing_limit", *(f"ratio {m[2]}" for m in MAP_LIMITS)], rows)
    grid = SeaStateGrid(hs, tp)
    for kind, text in (("max", f"{MAX_DURATION_H:g}-h maximum"), ("rms", "rms")):
        plot_overview(out_dir / f"fig7_limit_map_{kind}.png", note, text, grid,
                      ratios_for(kind), hs, tp, p, common, critical)
        plot_utilisation(out_dir / f"fig8_utilisation_{kind}.png", note, text,
                         grid, ratios_for(kind))


# Limits used in the figures that compare headings: (KPI id, threshold name)
COMPARE_LIMITS = [("nordforsk_max", "Transit passenger"),
                  ("iso6897_rms", "General-purpose buildings"),
                  ("iso6897_max", "Offshore fixed structures")]
RATIO_COLORS = LinearSegmentedColormap.from_list(
    "util", ["#257de0", "#f2f2f2", "#ec4647"])
HEADING_COLORS = LinearSegmentedColormap.from_list(
    "headings", ["#8fc1f5", "#257de0", "#0b2f5c"])


def compare_headings(out_dir, kpis, failures, ratios, hs, tp, p, note):
    """Tables and figures that put all headings side by side."""
    shares = heading_shares()
    headings = WAVE_HEADINGS_DEG
    hours = HOURS_PER_YEAR * p
    names = list(KPI_CASES)
    failed = np.array([[failures[h][n] for h in headings] for n in names])
    per_heading = failed @ hours                       # (KPI case, heading)
    average = per_heading @ shares
    envelope = failed.any(axis=1) @ hours              # fails in any heading
    write_csv(out_dir / "headings_kpi_cases.csv",
              ["kpi_case", *(f"nonworkable_h_{h:g}deg" for h in headings),
               "weighted_average_h", "any_heading_fails_h"],
              [[n, *np.round(row, 1), round(a, 1), round(e, 1)]
               for n, row, a, e in zip(names, per_heading, average, envelope)])
    write_csv(out_dir / "headings_ratio_per_sea_state.csv",
              ["kpi", "threshold", "hs_m", "tp_s", "probability",
               *(f"ratio_{h:g}deg" for h in headings), "worst_heading_deg"],
              [[k.id, k.reference, hs[i], tp[i], p[i],
                *(f"{ratios[h][k.id][i, k.ref]:.5g}" for h in headings),
                headings[int(np.argmax([ratios[h][k.id][i, k.ref]
                                        for h in headings]))]]
               for k in kpis for i in range(len(hs))])

    table = np.column_stack([per_heading, average, envelope])
    columns = [f"{h:g}°" for h in headings] + ["Average", "Any heading\nfails"]
    cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#257de0"])
    fig, axis = plt.subplots(figsize=(10.5, 5.6), layout="constrained")
    axis.imshow(table / hours.sum(), cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for (i, j), h in np.ndenumerate(table):
        axis.text(j, i, f"{h:,.0f}", ha="center", va="center", color=INK)
    axis.axvline(len(headings) - 0.5, color=INK, linewidth=1)
    axis.set_xticks(range(len(columns)), columns)
    axis.set_yticks(range(len(names)), names)
    axis.set(xlabel="Wave heading relative to the platform",
             title=f"Non-workable hours per year, of {hours.sum():,.0f} h")
    axis.spines[:].set_visible(False)
    axis.tick_params(length=0)
    save(fig, out_dir / "fig9_headings_hours.png", note)

    grid = SeaStateGrid(hs, tp)
    greys = LinearSegmentedColormap.from_list("greys", ["#f7f7f7", "#a8a8a8"])
    colors = [HEADING_COLORS(x) for x in np.linspace(0, 1, len(headings))]
    by_id = {k.id: k for k in kpis}
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.6), sharey=True,
                             layout="constrained")
    for axis, (kpi_id, threshold) in zip(axes, COMPARE_LIMITS):
        kpi = by_id[kpi_id]
        t = kpi.names.index(threshold)
        mesh = grid.cells(axis, hours, cmap=greys)
        reached = False
        for h, color in zip(headings, colors):
            hit, _ = grid.line(axis, ratios[h][kpi_id][:, t], [1.0],
                               colors=[color], linewidths=1.8)
            reached |= bool(hit)
        axis.set_title(f"{kpi.label}\n{threshold}"
                       + ("" if reached else " (not reached)"), fontsize=11)
    fig.colorbar(mesh, ax=axes, label="Hours per year")
    finish(fig, out_dir / "fig10_headings_limit_lines.png",
           "Nacelle: where each limit is reached, by wave heading", note,
           [Line2D([], [], color=c, linewidth=2, label=f"{h:g}°")
            for h, c in zip(headings, colors)], len(headings))

    print("\nNon-workable hours per year by wave heading:")
    print(" " * 38 + "".join(f"{h:>7g}°" for h in headings) + "  average      any")
    for n, row, a, e in zip(names, per_heading, average, envelope):
        print(f"  {n:<36}" + "".join(f"{x:8,.0f}" for x in row)
              + f"{a:9,.0f}{e:9,.0f}")


def plot_heading_maps(out_dir, kpis, ratios, hs, tp, note):
    """Hs-Tp maps per heading (fig11) and their change from the first (fig12)."""
    grid = SeaStateGrid(hs, tp)
    by_id = {k.id: k for k in kpis}
    headings = WAVE_HEADINGS_DEG
    rows = []
    for kpi_id, threshold in COMPARE_LIMITS:
        kpi = by_id[kpi_id]
        t = kpi.names.index(threshold)
        rows.append((f"{kpi.label}\n{threshold}",
                     [ratios[h][kpi_id][:, t] for h in headings]))

    norm = TwoSlopeNorm(vmin=0, vcenter=1, vmax=2)
    fig, axes = plt.subplots(len(rows), len(headings), squeeze=False,
                             figsize=(3.4 * len(headings) + 1.5, 3.2 * len(rows) + 1),
                             sharex=True, sharey=True, layout="constrained")
    for line, (label, values) in zip(axes, rows):
        for axis, h, ratio in zip(line, headings, values):
            mesh = grid.cells(axis, ratio, cmap=RATIO_COLORS, norm=norm)
            grid.line(axis, ratio, [1.0], colors="black", linewidths=1.4)
            axis.set_title(f"{h:g}°, highest {ratio.max():.2f}", fontsize=10)
            axis.label_outer()
        line[0].set_ylabel(f"{label}\n\nHs [m]")
    fig.colorbar(mesh, ax=axes, label="Response / limit (above 1 fails)",
                 extend="max", shrink=0.8)
    finish(fig, out_dir / "fig11_headings_maps.png",
           "Nacelle: response / limit for every wave heading", note,
           [Line2D([], [], color="black", linewidth=1.4, label="limit reached")], 1)

    if len(headings) < 2:
        return
    change = [(label, [100 * (v / values[0] - 1) for v in values[1:]])
              for label, values in rows]
    top = min(100, np.ceil(max(np.abs(c).max() for _, v in change for c in v) / 10) * 10)
    fig, axes = plt.subplots(len(rows), len(headings) - 1, squeeze=False,
                             figsize=(3.6 * len(headings), 3.2 * len(rows) + 1),
                             sharex=True, sharey=True, layout="constrained")
    for line, (label, values) in zip(axes, change):
        for axis, h, c in zip(line, headings[1:], values):
            mesh = grid.cells(axis, c, cmap=RATIO_COLORS,
                              norm=TwoSlopeNorm(0, -top, top))
            axis.set_title(f"{h:g}°, from {c.min():+.0f} to {c.max():+.0f} %",
                           fontsize=10)
            axis.label_outer()
        line[0].set_ylabel(f"{label}\n\nHs [m]")
    fig.colorbar(mesh, ax=axes, shrink=0.8, extend="both",
                 label=f"Change in response compared with {headings[0]:g}° [%]")
    fig.suptitle(f"Nacelle: change in response compared with {headings[0]:g}° waves",
                 fontsize=13)
    save(fig, out_dir / "fig12_headings_change.png", note)


def plot_heading_rao(out_dir, grid_data, grid_hs, grid_tp, note):
    """Heat maps of nacelle and yaw RAO over frequency and heading (fig13)."""
    headings = WAVE_HEADINGS_DEG
    # A mild sea state with energy over the whole wave range.
    i = int(np.flatnonzero((grid_tp == 9.0) & (grid_hs == 2.0))[0])
    panels = [("Horizontal acceleration", "(m/s²)/m"),
              ("Vertical acceleration", "(m/s²)/m"), ("Yaw", "deg/m")]
    maps = [[], [], []]
    for h in headings:
        d = grid_data[h]
        f, df = d["f_hz"], float(d["f_hz"][1] - d["f_hz"][0])
        r = PointResponse.from_prp(f, df, d["translation"][i], d["rotation"][i],
                                   d["hub"])
        for out, x in zip(maps, (r.acc[:, :2], r.acc[:, 2:],
                                 r.rot[:, 2:] * 180 / np.pi)):
            amplitude = np.sqrt(np.sum(np.abs(x) ** 2, axis=(0, 1)))
            out.append(rao(amplitude, f, df, grid_hs[i], grid_tp[i]))
    blues = LinearSegmentedColormap.from_list("b", ["#ffffff", "#257de0", "#0b2f5c"])
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), sharey=True, layout="constrained")
    for axis, (name, unit), z in zip(axes, panels, maps):
        mesh = axis.pcolormesh(f, headings, np.ma.masked_invalid(z), cmap=blues,
                               shading="gouraud" if len(headings) > 1 else "nearest",
                               vmin=0)
        fig.colorbar(mesh, ax=axis, label=f"RAO [{unit}]")
        axis.set(title=name, xlabel="Frequency [Hz]", xlim=(0.07, 0.35),
                 yticks=headings)
    axes[0].set_ylabel("Wave heading [deg]")
    fig.suptitle("Nacelle RAO by wave frequency and heading", fontsize=13)
    save(fig, out_dir / "fig13_headings_rao.png", note)


def plot_heading_surfaces(out_dir, kpis, grid_ratios, grid_hs, grid_tp, note):
    """3D surface (top) and heat map (bottom) at the Hs cut-off (fig14)."""
    headings = WAVE_HEADINGS_DEG
    if len(headings) < 2:
        return
    pick = np.flatnonzero(grid_hs == HS_CUTOFF_M)
    if pick.size < 2:
        return
    by_id = {k.id: k for k in kpis}
    periods = grid_tp[pick]
    x, y = np.meshgrid(periods, headings)
    fig = plt.figure(figsize=(17, 10), layout="constrained")
    for n, (kpi_id, threshold) in enumerate(COMPARE_LIMITS):
        kpi = by_id[kpi_id]
        t = kpi.names.index(threshold)
        z = np.array([grid_ratios[h][kpi_id][pick, t] for h in headings])
        spread = max(np.abs(z - 1).max(), 0.05)
        norm = TwoSlopeNorm(1, 1 - spread, 1 + spread)
        axis = fig.add_subplot(2, 3, n + 1, projection="3d")
        axis.plot_surface(x, y, z, facecolors=RATIO_COLORS(norm(z)), rstride=1,
                          cstride=1, shade=False, edgecolor=INK, linewidth=0.4)
        axis.set(xlabel="Tp [s]", ylabel="Heading [deg]", yticks=headings,
                 title=f"{kpi.label}\n{threshold}")
        axis.set_zlabel("Response / limit")
        axis.view_init(elev=28, azim=-60)
        axis = fig.add_subplot(2, 3, n + 4)
        mesh = axis.pcolormesh(periods, headings, z, cmap=RATIO_COLORS, norm=norm,
                               shading="gouraud")
        if z.min() < 1 < z.max():
            axis.contour(periods, headings, z, [1.0], colors="black", linewidths=1.4)
        axis.set(xlabel="Tp [s]", ylabel="Wave heading [deg]", yticks=headings)
        fig.colorbar(mesh, ax=axis, label="Response / limit")
    fig.suptitle(f"Nacelle at Hs = {HS_CUTOFF_M:g} m: response / limit by period and "
                 "heading (red = above the limit, black line = limit)", fontsize=13)
    save(fig, out_dir / "fig14_headings_3d.png", note)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rerun", action="store_true", help="ignore cached spectra")
    parser.add_argument("--raster", type=Path, default=RASTER)
    parser.add_argument("--yaml", type=Path, default=YAML)
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--note", default="", help="caption printed on figures")
    args = parser.parse_args()
    args.yaml, args.out = args.yaml.resolve(), args.out.resolve()
    heading_shares()                       # check the settings before a long run
    for heading in WAVE_HEADINGS_DEG:
        heading_dir(args.out, heading).mkdir(parents=True, exist_ok=True)

    kpis = build_kpis()
    hs, tp, p = load_raster(args.raster)
    grid_hs, grid_tp = grid_states()
    run_missing({"scatter": (hs, tp), "grid": (grid_hs, grid_tp)},
                args.yaml, args.out, args.rerun)

    failures, ratios, grid_data, grid_ratios = {}, {}, {}, {}
    for heading in WAVE_HEADINGS_DEG:
        folder = heading_dir(args.out, heading)
        note = f"Wave heading {heading:g}°" + (f"; {args.note}" if args.note else "")
        print(f"\n=== Wave heading {heading:g} deg ===")
        data = load_spectra("scatter", hs, tp, args.yaml, args.out, heading)
        results = evaluate(data, kpis)
        write_tables(folder, kpis, results, hs, tp, p)
        failures[heading] = write_kpi_cases(folder, kpis, results, p)
        ratios[heading] = {k.id: k.ratios(results["nacelle"][0][k.id]) for k in kpis}
        write_extremes(folder, data, results, hs, tp, p)
        plot_exceedance(folder, kpis, results, p, note)
        plot_factors(folder, kpis, results, p, note)
        plot_cases_and_maps(folder, kpis, data, results, hs, tp, p, note)

        grid = load_spectra("grid", grid_hs, grid_tp, args.yaml, args.out, heading)
        grid_results = evaluate(grid, kpis)
        grid_data[heading] = grid
        grid_ratios[heading] = {k.id: k.ratios(grid_results["nacelle"][0][k.id])
                                for k in kpis}
        write_limiting_hs(folder, kpis, grid_results, grid_hs, grid_tp)
        plot_frequency(folder, grid_results, grid_hs, grid_tp, note)
        plot_limiting_hs(folder, kpis, grid_results, grid_hs, grid_tp, note)
    compare_headings(args.out, kpis, failures, ratios, hs, tp, p, args.note)
    plot_heading_maps(args.out, kpis, ratios, hs, tp, args.note)
    plot_heading_rao(args.out, grid_data, grid_hs, grid_tp, args.note)
    plot_heading_surfaces(args.out, kpis, grid_ratios, grid_hs, grid_tp, args.note)
    print(f"\nTables and figures are in {args.out}")


if __name__ == "__main__":
    main()
