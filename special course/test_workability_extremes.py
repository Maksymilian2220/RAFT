import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "_workability_under_test", Path(__file__).with_name("workability.py")
)
workability = importlib.util.module_from_spec(spec)
with patch.dict(sys.modules, {"raft": ModuleType("raft")}):
    spec.loader.exec_module(workability)
_short_term_extreme_metrics = workability._short_term_extreme_metrics


def test_short_term_extreme_uses_response_spectral_moments():
    spectrum = np.array([2.0, 2.0])
    frequencies_rad = np.array([1.0, 2.0])
    moment_0 = 4.0
    moment_2 = 10.0
    response_tz_s = 2.0 * np.pi * np.sqrt(moment_0 / moment_2)

    metrics = _short_term_extreme_metrics(
        spectrum, frequencies_rad, 1.0, duration_s=4.0 * response_tz_s
    )

    assert metrics["response_tz_s"] == pytest.approx(response_tz_s)
    assert metrics["zero_upcrossings"] == pytest.approx(4.0)
    assert metrics["mpm"] == pytest.approx(np.sqrt(2.0 * moment_0 * np.log(4.0)))


def test_short_term_extreme_handles_zero_response():
    metrics = _short_term_extreme_metrics(
        np.zeros(2), np.array([1.0, 2.0]), 1.0, duration_s=3600.0
    )

    assert metrics == {
        "response_tz_s": None,
        "zero_upcrossings": 0.0,
        "mpm": 0.0,
    }


def test_short_term_extreme_requires_multiple_upcrossings():
    spectrum = np.ones(2)
    frequencies_rad = np.array([1.0, 2.0])
    response_tz_s = 2.0 * np.pi * np.sqrt(2.0 / 5.0)

    with pytest.raises(ValueError, match="more than one response"):
        _short_term_extreme_metrics(
            spectrum,
            frequencies_rad,
            1.0,
            duration_s=0.5 * response_tz_s,
        )
