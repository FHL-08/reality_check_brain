"""Public UR e-Series command semantics and the simulator's servo parameters."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

UR_SERVO_DT = 0.002
DEFAULT_SERVOJ_GAIN = 300
DEFAULT_SERVOJ_LOOKAHEAD_S = 0.1
SERVOJ_BRAKE_POLICY = "servoj-2ms-hold-reference"


@dataclass(frozen=True)
class ServoJ:
    """Position feedback on the encoder position projected by the lookahead."""

    stiffness_at_default_gain: tuple[float, ...]
    gain: int = DEFAULT_SERVOJ_GAIN
    lookahead_s: float = DEFAULT_SERVOJ_LOOKAHEAD_S

    def __post_init__(self) -> None:
        k = np.asarray(self.stiffness_at_default_gain, dtype=float)
        if k.shape != (6,) or not np.isfinite(k).all() or np.any(k <= 0):
            raise ValueError("servo stiffness requires six positive finite coefficients")
        if not (100 <= self.gain <= 2000 and 0.03 <= self.lookahead_s <= 0.2):
            raise ValueError("servoJ gain or lookahead is outside its URScript range")

    @classmethod
    def cell_model(cls) -> ServoJ:
        """Use the published cell's stiffness as a simulation prior."""
        from brain.control.engine_limits import engine_limits

        engine_limits()
        from rc_engine.embodiment import ARM_KP

        return cls(tuple(ARM_KP))

    @property
    def stiffness(self) -> np.ndarray:
        return np.asarray(self.stiffness_at_default_gain) * (self.gain / DEFAULT_SERVOJ_GAIN)

    @property
    def damping(self) -> np.ndarray:
        return self.lookahead_s * self.stiffness

    def configure_actuators(self, model, actuator_ids: np.ndarray) -> None:
        model.opt.timestep = UR_SERVO_DT
        model.actuator_gainprm[actuator_ids, 0] = self.stiffness
        model.actuator_biasprm[actuator_ids, 1] = -self.stiffness
        model.actuator_biasprm[actuator_ids, 2] = -self.damping
        model.actuator_ctrllimited[actuator_ids] = False
