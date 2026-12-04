from dataclasses import replace

import numpy as np
import torch

from brain.control.dq_kinematics import CELL_HOME_Q, UR12eDQKinematics
from brain.control.engine_limits import engine_limits
from brain.control.hard_barrier import box_rows, braking_chart, learned_rows
from brain.control.learned_envelope import MarginEnvelope, MarginJets, MarginNet


def _rate(value):
    return np.r_[value, np.zeros(5)]


def _search_rows(system, anchor, actions, true_margin):
    rows, bounds = system
    action_matrix = np.array([_rate(u) for u in actions])
    features = np.column_stack((action_matrix, np.abs(action_matrix - anchor)))
    certified = np.all(features @ rows.T <= bounds + 1e-12, axis=1)
    margins = np.array([true_margin(u) for u in actions])
    assert certified.any()
    assert np.min(margins) < -1e-3
    assert np.min(margins[certified]) >= -1e-10


def test_learned_curvature_certificate_against_true_action_box():
    anchor = _rate(0.0)
    chart = braking_chart(np.zeros(6), anchor, _rate(-0.5), _rate(0.5), np.ones(6), 1.0, 1)
    boundary = 0.1
    H = np.zeros((len(chart.q), 6, 6))
    H[0, 0, 0] = 1.0
    jets = MarginJets(np.array([1 - np.cos(boundary)]), np.zeros((1, 6)), H)
    _search_rows(
        learned_rows(jets, chart, anchor),
        anchor,
        np.linspace(-0.5, 0.5, 501),
        lambda u: np.cos(u) - np.cos(boundary),
    )


def test_secant_radius_certificate_across_the_braking_kink():
    anchor = _rate(0.55)
    chart = braking_chart(np.zeros(6), anchor, _rate(0.0), _rate(0.7), np.full(6, 0.5), 1.0, 1)
    boundary = 0.85
    jets = MarginJets(
        boundary - chart.q[:, 0],
        np.repeat(_rate(-1)[None], len(chart.q), axis=0),
        np.zeros((len(chart.q), 6, 6)),
    )
    _search_rows(
        learned_rows(jets, chart, anchor),
        anchor,
        np.linspace(0, 0.7, 701),
        lambda u: boundary - (u + max(0.0, u - 0.5)),
    )


def test_box_curvature_certificate_against_true_kinematics():
    kin = UR12eDQKinematics.official_cell()
    q = CELL_HOME_Q.copy()
    radial = kin.fk_tool0(q).pos - kin.base_pos
    q[0] -= np.arctan2(radial[1], radial[0])
    limit = np.hypot(*radial[:2]) * np.cos(0.16)
    limits = replace(
        engine_limits(),
        box_bodies=("tool0",),
        box_axes=np.array([0]),
        box_signs=np.array([1]),
        box_bounds=np.array([limit]),
    )
    anchor = _rate(0.0)
    chart = braking_chart(q, anchor, _rate(-0.4), _rate(0.4), np.ones(6), 1.0, 1)
    rows, bounds, _ = box_rows(kin, limits, chart, anchor)

    def true_margin(u):
        return kin.fk_tool0(q + _rate(u)).pos[0] - kin.base_pos[0] - limit

    _search_rows((rows, bounds), anchor, np.linspace(-0.4, 0.4, 401), true_margin)


def test_chart_includes_the_physics_substeps():
    anchor = _rate(0.85)
    chart = braking_chart(
        np.zeros(6),
        anchor,
        _rate(0.8),
        _rate(0.9),
        np.full(6, 0.5),
        0.05,
        10,
    )
    expected = 0.005 * np.cumsum(np.repeat([0.85, 0.35], 10))
    np.testing.assert_allclose(chart.q[:, 0], expected, rtol=0, atol=1e-14)


def test_hidden_tanh_curvature_is_covered():
    net = MarginNet(0, 1).double()
    with torch.no_grad():
        net.first.weight.zero_()
        net.first.weight[0, 0] = 6.0
        net.first.bias.fill_(0.6)
        net.last.weight.fill_(1.0)
        net.last.bias.zero_()
    env = MarginEnvelope(net, 0.0)
    x = np.zeros((1, 6))
    step = _rate(0.01)
    jets = env.jets(x, np.empty((1, 0)), step[None])
    actual = net(torch.from_numpy(x + step), torch.empty((1, 0), dtype=torch.float64)).item()
    error = abs(actual - (jets.values[0] + jets.gradients[0] @ step))
    assert error > 0
    assert error <= 0.5 * step @ jets.hessians[0] @ step
