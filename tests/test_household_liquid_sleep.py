"""Container sleep armed after the reset settling (sleep `containers_after_reset`): the wake limit during the reset,
the rigid carry of the frozen particles with their container, the rest poses taken at the end of the reset, and the
unchanged `containers` rule. Unit level: a stand-in fluid, no SPH backend."""

from __future__ import annotations

import numpy as np
import pytest

from robouse.backends.household.liquid import config as C
from robouse.backends.household.liquid.contact import ContainerSleep


class _Mesh:
    hi = np.array([0.05, 0.05, 0.3])
    lo = np.array([-0.05, -0.05, 0.0])

    def within(self, pts, pos, R, d):
        return np.zeros(len(pts), bool)


class _Fluid:
    def __init__(self, x):
        self.x = np.asarray(x, np.float32)
        self.time = 0.0
        self.free_mask = np.ones(len(x), bool)

    def positions(self):
        return self.x


def _rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _sleep(settle_m):
    p0 = {"bottle": (np.array([1.0, 0.0, 0.8]), np.eye(3))}
    return ContainerSleep({"bottle": _Mesh()}, p0, 0.0025, {"bottle"}, settle_m=settle_m)


def test_containers_wakes_on_micrometre_settling():
    s, f = _sleep(None), _Fluid([[1.0, 0.0, 0.85]])
    s.update(f, {"bottle": (np.array([1.0, 0.0, 0.8 - 6e-6]), _rz(1e-5))})
    assert not s.sleeping and s.wake_body == "bottle"


def test_after_reset_carries_settling_then_strict():
    s = _sleep(5e-4)
    f = _Fluid([[1.0, 0.0, 0.85], [1.01, 0.0, 0.9]])
    p1, R1 = np.array([1.0, 0.0, 0.8 - 6e-6]), _rz(2e-5)
    s.update(f, {"bottle": (p1, R1)})
    assert s.sleeping and s.settling and 0 < s.settle_motion_m < 5e-4
    before = f.x.astype(np.float64).copy()
    s.end_settling(f, {"bottle": (p1, R1)}, np.array(["bottle", "bottle"], dtype=object))
    want = (before - [1.0, 0.0, 0.8]) @ R1.T + p1
    assert np.allclose(f.x, want, atol=1e-6) and not s.settling and s.sleeping
    s.update(f, {"bottle": (p1, R1)})  # at the new rest pose: still asleep
    assert s.sleeping
    s.update(f, {"bottle": (p1 + [0, 0, 2e-5], R1)})  # after the reset the 1e-5 m rule applies
    assert not s.sleeping


def test_after_reset_large_settling_wakes():
    s, f = _sleep(5e-4), _Fluid([[1.0, 0.0, 0.85]])
    s.update(f, {"bottle": (np.array([1.0, 0.0, 0.79]), np.eye(3))})
    assert not s.sleeping
    x = f.x.copy()
    s.end_settling(f, {"bottle": (np.array([1.0, 0.0, 0.79]), np.eye(3))}, np.array(["bottle"], dtype=object))
    assert np.array_equal(f.x, x)  # a woken liquid is not moved


@pytest.mark.parametrize("sleep", ["containers", "containers_after_reset"])
def test_sleep_values_accepted(sleep):
    assert sleep in C.SLEEP
