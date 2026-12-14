import pytest

import xpuruntime_rs as xrt


def test_version_is_date_based():
    major, minor, patch = xrt.__version__.split(".")
    assert (major, minor) == ("0", "0")
    assert len(patch) == 8  # YYYYMMDD


def test_cpu_backend():
    assert "cpu" in xrt.available_backends()
    assert xrt.get_device_count("cpu") == 1


def test_unknown_backend():
    with pytest.raises(ValueError):
        xrt.get_device_count("lpu")
