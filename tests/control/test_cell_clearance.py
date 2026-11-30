import mujoco
import numpy as np
import pytest

from brain.control.cell_clearance import CellClearance


def test_calibrated_clearance_gradient_and_pair_exemption():
    model = mujoco.MjModel.from_xml_string("""
        <mujoco>
          <worldbody>
            <body name="robot">
              <body name="link">
                <joint name="arm" axis="0 0 1"/>
                <geom name="tool" type="sphere" size="0.1" pos="1 0 0" mass="1"/>
              </body>
            </body>
            <geom name="table" type="sphere" size="0.1" pos="1 0.22 0"/>
          </worldbody>
        </mujoco>
    """)
    guard = CellClearance(model, ("arm",), robot_root="robot", query_distance_m=0.1)
    (row,) = guard.rows(np.zeros(1), frozenset())
    h = np.cbrt(np.finfo(float).eps)
    (before,) = guard.rows(np.array([-h]), frozenset())
    (after,) = guard.rows(np.array([h]), frozenset())
    assert row.distance_m == pytest.approx(0.02)
    assert row.grad_q[0] == pytest.approx((after.distance_m - before.distance_m) / (2 * h))
    assert row.grad_q[0] < 0
    assert guard.rows(np.zeros(1), frozenset((frozenset(("table", "tool")),))) == []
