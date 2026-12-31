
"""Frequency-domain workability KPIs for a floating wind turbine.

Pure post-processing: numpy in, numpy out, no RAFT import. Every KPI is reduced
to the same shape so that factors, threshold ladders and interpolation work the
same way for all of them:

    values : (C,)    one number per component (direction, 1/3-octave band, ...)
    limits : (T, C)  one row per threshold, ordered from strict to lenient

    ratio[t] = max over components of values / limits[t]
    sea state is non-workable for threshold t and limit factor k if
        ratio[t] >= k          (limit scaled to k * limit)

Accelerations are m/s^2, angles deg, frequencies Hz, PSDs one-sided per Hz.
"""

from dataclasses import dataclass, field

import numpy as np

G = 9.81

# --------------------------------------------------------------------------
# Frequency weightings (ISO 2631-1 / ISO 8041 analytical filter magnitudes)
# --------------------------------------------------------------------------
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


# --------------------------------------------------------------------------
# ISO 6897:1984, rms acceleration at 1/3-octave centres [m/s^2]
# --------------------------------------------------------------------------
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


# --------------------------------------------------------------------------
# Response at one location
# --------------------------------------------------------------------------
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

    def rms(self, psd, weight=None):
        w = 1.0 if weight is None else weighting(weight, self.f_hz)
        return float(np.sqrt(np.sum(psd * w**2) * self.df))

    def mpm(self, psd, duration_s):
        """Rayleigh most probable maximum of a zero-mean narrow-band process."""
        m0 = np.sum(psd) * self.df
        m2 = np.sum(psd * self.f_hz**2) * self.df
        if m0 <= 0:
            return 0.0
        n = max(duration_s * np.sqrt(m2 / m0), np.e)
        return float(np.sqrt(2 * m0 * np.log(n)))


# --------------------------------------------------------------------------
# KPI definitions
# --------------------------------------------------------------------------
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


def _iso2631_combined(r, k_xy, k_z):
    return np.sqrt(k_xy**2 * r.rms(_horizontal(r), "Wd") ** 2
                   + k_z**2 * r.rms(r.acc_psd[2], "Wk") ** 2)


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


def build_kpis(exposure_h=8.0, mpm_duration_s=600.0,
               half_stance_m=0.25, cog_height_m=0.91):
    """All KPIs from the workability chapter. Edit limits here, nowhere else."""
    T = exposure_h * 3600.0
    nordforsk = {  # vertical, horizontal [m/s^2], roll/pitch [deg]
        "Cruise liner": (0.02 * G, 0.03 * G, 2.0),
        "Transit passenger": (0.05 * G, 0.04 * G, 2.5),
        "Intellectual work": (0.10 * G, 0.05 * G, 3.0),
        "Heavy manual work": (0.15 * G, 0.07 * G, 4.0),
        "Light manual work": (0.20 * G, 0.10 * G, 6.0),
    }
    nf = dict(thresholds=nordforsk,
              components=("vertical", "horizontal", "tilt"),
              reference="Transit passenger", valid_hz=(0.0, np.inf),
              interpolate=("Cruise liner", "Intellectual work"))
    return [
        KPI("nordforsk_rms", "Nordforsk (rms)", compute=lambda r: np.array([
            r.rms(r.acc_psd[2]), r.rms(_horizontal(r)), r.rms(_tilt(r))]), **nf),
        # Same limits, but against the most probable maximum in 10 minutes. This
        # is what the thesis chapter and Lange et al. (2024) actually compare.
        KPI("nordforsk_mpm", "Nordforsk (10-min maximum)",
            compute=lambda r: np.array([
                r.mpm(r.acc_psd[2], mpm_duration_s),
                r.mpm(_horizontal(r), mpm_duration_s),
                r.mpm(_tilt(r), mpm_duration_s)]), **nf),
        KPI("iso2631_comfort", "ISO 2631 comfort",
            {"Perception": 0.015, "A little uncomfortable": 0.315,
             "Fairly uncomfortable": 0.5, "Uncomfortable": 0.8,
             "Very uncomfortable": 1.25, "Extremely uncomfortable": 2.0},
            ("a_w",), lambda r: np.array([_iso2631_combined(r, 1.0, 1.0)]),
            "A little uncomfortable", (0.5, 80.0),
            ("Perception", "Fairly uncomfortable")),
        KPI("iso2631_health_evdv", "ISO 2631 health (eVDV)",
            {"Potential risk": 8.5, "Likely risk": 17.0}, ("eVDV",),
            lambda r: np.array([1.4 * _iso2631_combined(r, 1.4, 1.0) * T**0.25]),
            "Potential risk", (0.5, 80.0)),
        KPI("iso2631_health_rms", "ISO 2631 health (quadratic)",
            {"Potential risk": 73.48, "Likely risk": 146.97}, ("a_w T^0.5",),
            lambda r: np.array([_iso2631_combined(r, 1.4, 1.0) * T**0.5]),
            "Potential risk", (0.5, 80.0)),
        KPI("iso2631_sickness", "ISO 2631 motion sickness",
            {"10 % vomiting": 10.0, "15 % vomiting": 15.0}, ("MSI %",),
            lambda r: np.array([r.rms(r.acc_psd[2], "Wf") * T**0.5 / 3.0]),
            "10 % vomiting", (0.1, 0.5)),
        KPI("iso6897", "ISO 6897", ISO6897,
            tuple(f"{f:g} Hz" for f in ISO6897_F),
            lambda r: third_octave_rms(_horizontal(r), r.f_hz, r.df),
            "General-purpose buildings", (0.063, 1.0),
            ("Perception, average", "Offshore fixed structures")),
        # Velocity limits are the same criterion (v = 0.028 a), so not repeated.
        KPI("iso20283", "ISO 20283-5",
            {"Cabins": 0.125, "Offices": 0.161, "Bridge, control room": 0.179,
             "Workspaces": 0.214}, ("x", "y", "z"),
            lambda r: np.array([r.rms(p, "Wm") for p in r.acc_psd]),
            "Workspaces", (1.0, 80.0)),
        KPI("abs_comf", "ABS passenger comfort",
            {"COMF+": (0.0715, 30.0), "COMF": (0.0715, np.inf)},
            ("a_w", "MSDV"),
            lambda r: np.array([r.rms(r.acc_psd.sum(axis=0), "Wm"),
                                r.rms(r.acc_psd[2], "Wf") * T**0.5]),
            "COMF", (1.0, 80.0)),
        KPI("mii", "Motion-induced interruptions",
            {"Possible": 0.1, "Probable": 0.5, "Serious": 1.5, "Severe": 3.0,
             "Extreme": 5.0}, ("MII/min",),
            lambda r: np.array([mii_per_minute(r, half_stance_m, cog_height_m)]),
            "Possible", (0.0, np.inf)),
    ]
