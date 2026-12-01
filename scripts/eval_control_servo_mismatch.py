"""Local servo-uncertainty mismatch-corner matrix.

This harness isolates the servo certificate with hard joint/speed/force rows
and open learned-collision margins. It is servo-layer evidence, not a scene
collision certification result.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from types import SimpleNamespace

import mujoco
import numpy as np

import brain.control.vpp_controller as vpp
from brain.control.dq_kinematics import CELL_HOME_Q
from brain.control.learned_envelope import MarginJets
from brain.control.mujoco_driver import MujocoURDriver
from brain.control.ur_servo import ServoJ
from brain.control.vpp_controller import VPPController
from brain.types import TwistCommand


class OpenBound:
    context = ()

    def check(self, scene, state):
        return None


class OpenLaw:
    def bind(self, *args):
        return OpenBound()

    def jets(self, compiled, q, width):
        jet = MarginJets(np.array([10.0]), np.zeros((1, 6)), np.zeros((1, 6, 6)))
        return jet, jet


def open_init(kin, servo, model_paths, cpu, disturbance):
    vpp._worker = vpp._ChartCompiler(kin, servo, {False: OpenLaw(), True: OpenLaw()}, disturbance)


CASES = {
    "nominal": (1.0, 1.0, 0),
    "stiff": (1.5, 1.5, 0),
    "soft": (0.5, 0.5, 0),
    "stiff-underdamped": (1.5, 0.5, 0),
    "soft-overdamped": (0.5, 1.5, 0),
    "interior": (1.2, 0.8, 1),
    "delay": (1.0, 1.0, 2),
}


def run_case(name, stiffness, damping, delay, identification_ticks=400, hold_ticks=250):
    servo = ServoJ.cell_model()
    from rc_engine.embodiment import robot_spec

    model = robot_spec().compile()
    data = mujoco.MjData(model)
    data.qpos[:6] = CELL_HOME_Q
    driver = MujocoURDriver(
        model, data, {}, servo,
        servo_stiffness_scale=np.full(6, stiffness), servo_damping_scale=np.full(6, damping),
        actuator_delay_ticks=delay,
    )
    vpp._init_refresh = open_init
    control = VPPController(servoj=servo)
    control.laws = {False: OpenLaw(), True: OpenLaw()}
    scene = SimpleNamespace(objects=[], held_parts=[])
    widths = []
    try:
        state = driver.read()
        frequencies = np.array([0.8, 1.0, 1.2, 1.4, 1.6, 1.8])
        for tick in range(identification_ticks):
            target = CELL_HOME_Q + 0.03 * np.sin(2 * np.pi * frequencies * tick * driver.dt)
            state = driver.servoj(target)
            control.observe(state)
        for _ in range(100):
            state = driver.servoj(CELL_HOME_Q)
            control.observe(state)
        if driver.stop is not None:
            return {"case": name, "error": f"identification protective stop {driver.stop.limit}"}
        widths.append(float(np.max(control.identification.current.stiffness_high - control.identification.current.stiffness_low)))
        command_intent = TwistCommand(np.zeros(3), np.zeros(3), 0.0, "servo mismatch powered hold")
        control.refresh(state, scene, twist_cmd=command_intent)
        entry_speed = float(np.max(np.abs(state.q_dot)))
        peak_speed = entry_speed
        peak_lag = 0.0
        for _ in range(hold_ticks):
            command = control.step(state, command_intent, scene=scene)
            state = driver.servoj(command.q_cmd, gripper_closure=command.gripper_norm)
            peak_speed = max(peak_speed, float(np.max(np.abs(state.q_dot))))
            peak_lag = max(peak_lag, float(np.max(np.abs(state.servo_reference - state.q))))
            widths.append(float(np.max(control.identification.current.stiffness_high - control.identification.current.stiffness_low)))
            if driver.stop is not None:
                break
        uncertainty = control.identification.current
        return {
            "case": name,
            "plant": {"stiffness": stiffness, "damping": damping, "delay_ticks": delay},
            "admitted": True,
            "protective_stop": None if driver.stop is None else driver.stop.limit,
            "initial_width": widths[0],
            "final_width": widths[-1],
            "width_monotone": all(later <= earlier + 1e-12 for earlier, later in itertools.pairwise(widths)),
            "estimator_updates": control.identification.updates,
            "inconsistencies": control.identification.inconsistencies,
            "inflation": uncertainty.inflation,
            "entry_speed_radps": entry_speed,
            "final_speed_radps": float(np.max(np.abs(state.q_dot))),
            "peak_speed_radps": peak_speed,
            "peak_target_lag_rad": peak_lag,
            "handoffs": control.handoffs,
            "late_refreshes": control.late_refreshes,
            "rejected_refreshes": control.rejected_refreshes,
            "ratio_boxes": {
                "stiffness_low": uncertainty.stiffness_low.tolist(),
                "stiffness_high": uncertainty.stiffness_high.tolist(),
                "damping_low": uncertainty.damping_low.tolist(),
                "damping_high": uncertainty.damping_high.tolist(),
            },
        }
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        return {"case": name, "error": f"{type(exc).__name__}: {str(exc).splitlines()[0]}"}
    finally:
        control.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", default=",".join(CASES))
    parser.add_argument("--output")
    args = parser.parse_args()
    results = []
    for name in args.cases.split(","):
        stiffness, damping, delay = CASES[name]
        result = run_case(name, stiffness, damping, delay)
        results.append(result)
        print(json.dumps(result, sort_keys=True), flush=True)
    report = {"cases": results, "all_clean": all("error" not in row and row["protective_stop"] is None for row in results)}
    if args.output:
        with open(args.output, "w") as stream:
            json.dump(report, stream, indent=2)
    print(json.dumps({"all_clean": report["all_clean"]}))
    return 0 if report["all_clean"] else 1


if __name__ == "__main__":
    sys.exit(main())
