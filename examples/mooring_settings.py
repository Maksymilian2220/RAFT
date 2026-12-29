"""Shared unified mooring settings for RAFT example runs."""

UNIFIED_MOORING_SETTINGS = {
    "moorMod": 2,
    "water_density": 1025.0,
    "line_type": {
        "diameter": 0.185,
        "mass_density": 685.0,
        "stiffness": 3270e6,
        "transverse_added_mass": 1.0,
        "tangential_added_mass": 1.0,
        "transverse_drag": 2.0,
        "tangential_drag": 1.15,
    },
}


def align_mooring(design: dict) -> None:
    """Apply the unified MoorPy dynamic mooring coefficients to a design."""
    mooring = design["mooring"]
    mooring["moorMod"] = UNIFIED_MOORING_SETTINGS["moorMod"]
    mooring["water_density"] = UNIFIED_MOORING_SETTINGS["water_density"]

    line_types = mooring["line_types"]
    if len(line_types) != 1:
        raise ValueError(
            "Unified mooring settings require exactly one mooring line type"
        )

    line_types[0].update(UNIFIED_MOORING_SETTINGS["line_type"])


def align_mooring_coefficients(design: dict) -> None:
    """Match OrcaFlex mooring dynamics while preserving RAFT line geometry."""
    mooring = design["mooring"]
    mooring["moorMod"] = UNIFIED_MOORING_SETTINGS["moorMod"]
    mooring["water_density"] = UNIFIED_MOORING_SETTINGS["water_density"]

    line_types = mooring["line_types"]
    if len(line_types) != 1:
        raise ValueError(
            "Matching requires exactly one mooring line type"
        )

    coefficients = UNIFIED_MOORING_SETTINGS["line_type"]
    for key in (
        "transverse_added_mass",
        "tangential_added_mass",
        "transverse_drag",
        "tangential_drag",
    ):
        line_types[0][key] = coefficients[key]
