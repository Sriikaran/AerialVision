"""
MotionModel — Protocol and concrete implementations for Kalman-based stabilizers.

Separates the motion model from the Kalman filter mechanics, enabling
experimentation without touching the filter implementation.

Available models:
    ConstantVelocity   — 4-state [cx, cy, vx, vy]
    ConstantAccel      — 6-state [cx, cy, vx, vy, ax, ay]
    NearlyConstantTurn — 6-state (future, for coordinated turns)

Usage:
    model = ConstantAccel(process_noise=1.5)
    F, H, Q = model.F, model.H, model.Q
    state = model.init_state(cx=100, cy=200)
    state = model.predict(state)
    state = model.update(state, meas_cx, meas_cy, R)
"""

from __future__ import annotations
from typing import Protocol, NamedTuple
import numpy as np


class KFMatrices(NamedTuple):
    """State matrices for a Kalman step."""
    x: np.ndarray    # state vector
    P: np.ndarray    # state covariance


class MotionModel(Protocol):
    """Protocol for motion models used by KalmanEMAStabilizer."""

    @property
    def state_dim(self) -> int: ...

    @property
    def meas_dim(self) -> int: ...

    @property
    def F(self) -> np.ndarray: ...    # transition matrix

    @property
    def H(self) -> np.ndarray: ...    # observation matrix

    @property
    def Q(self) -> np.ndarray: ...    # process noise covariance

    def init_state(self, cx: float, cy: float) -> KFMatrices: ...

    def predict(self, km: KFMatrices) -> KFMatrices: ...

    def update(self, km: KFMatrices, cx: float, cy: float,
               R: np.ndarray) -> tuple[KFMatrices, np.ndarray]: ...

    def get_position(self, km: KFMatrices) -> tuple[float, float]: ...

    def get_velocity(self, km: KFMatrices) -> tuple[float, float]: ...


# ============================================================
# Constant Velocity — 4-state [cx, cy, vx, vy]
# ============================================================

class ConstantVelocity:
    """
    Constant velocity motion model.
    State: [cx, cy, vx, vy]
    Transition: cx += vx (first-order Euler integration)
    """

    def __init__(self, process_noise: float = 2.0, init_cov: float = 50.0):
        self._q = process_noise
        self._init_cov = init_cov

        self._F = np.array([[1, 0, 1, 0],
                            [0, 1, 0, 1],
                            [0, 0, 1, 0],
                            [0, 0, 0, 1]], dtype=np.float64)
        self._H = np.array([[1, 0, 0, 0],
                            [0, 1, 0, 0]], dtype=np.float64)
        self._Q = np.eye(4) * process_noise
        self._I = np.eye(4)

    @property
    def name(self) -> str:
        return "constant_velocity"

    @property
    def state_dim(self) -> int:
        return 4

    @property
    def meas_dim(self) -> int:
        return 2

    @property
    def F(self) -> np.ndarray:
        return self._F

    @property
    def H(self) -> np.ndarray:
        return self._H

    @property
    def Q(self) -> np.ndarray:
        return self._Q

    def init_state(self, cx: float, cy: float) -> KFMatrices:
        x = np.array([cx, cy, 0.0, 0.0], dtype=np.float64)
        P = np.eye(4) * self._init_cov
        return KFMatrices(x, P)

    def predict(self, km: KFMatrices) -> KFMatrices:
        x = self._F @ km.x
        P = self._F @ km.P @ self._F.T + self._Q
        return KFMatrices(x, P)

    def update(self, km: KFMatrices, cx: float, cy: float,
               R: np.ndarray) -> tuple[KFMatrices, np.ndarray]:
        z = np.array([cx, cy])
        y = z - self._H @ km.x
        S = self._H @ km.P @ self._H.T + R
        K = km.P @ self._H.T @ np.linalg.inv(S)
        x_new = km.x + K @ y
        P_new = (self._I - K @ self._H) @ km.P
        return KFMatrices(x_new, P_new), y

    def get_position(self, km: KFMatrices) -> tuple[float, float]:
        return float(km.x[0]), float(km.x[1])

    def get_velocity(self, km: KFMatrices) -> tuple[float, float]:
        return float(km.x[2]), float(km.x[3])


# ============================================================
# Constant Acceleration — 6-state [cx, cy, vx, vy, ax, ay]
# ============================================================

class ConstantAccel:
    """
    Constant acceleration motion model.
    State: [cx, cy, vx, vy, ax, ay]
    Transition: cx += vx + 0.5*ax, vx += ax (2nd-order Euler)

    Noticeably better during aggressive drone maneuvers.
    Recommended for high-agility targets.
    """

    def __init__(self, process_noise: float = 1.5, init_cov: float = 50.0):
        self._q = process_noise
        self._init_cov = init_cov

        # x[t+1] = F @ x[t]
        # [cx]   [1 0 1 0 0.5 0  ] [cx]
        # [cy]   [0 1 0 1 0   0.5] [cy]
        # [vx] = [0 0 1 0 1   0  ] [vx]
        # [vy]   [0 0 0 1 0   1  ] [vy]
        # [ax]   [0 0 0 0 1   0  ] [ax]
        # [ay]   [0 0 0 0 0   1  ] [ay]
        self._F = np.array([
            [1, 0, 1, 0, 0.5, 0  ],
            [0, 1, 0, 1, 0,   0.5],
            [0, 0, 1, 0, 1,   0  ],
            [0, 0, 0, 1, 0,   1  ],
            [0, 0, 0, 0, 1,   0  ],
            [0, 0, 0, 0, 0,   1  ],
        ], dtype=np.float64)

        self._H = np.array([
            [1, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0],
        ], dtype=np.float64)

        self._Q = np.eye(6) * process_noise
        self._I = np.eye(6)

    @property
    def name(self) -> str:
        return "constant_accel"

    @property
    def state_dim(self) -> int:
        return 6

    @property
    def meas_dim(self) -> int:
        return 2

    @property
    def F(self) -> np.ndarray:
        return self._F

    @property
    def H(self) -> np.ndarray:
        return self._H

    @property
    def Q(self) -> np.ndarray:
        return self._Q

    def init_state(self, cx: float, cy: float) -> KFMatrices:
        x = np.array([cx, cy, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        P = np.eye(6) * self._init_cov
        return KFMatrices(x, P)

    def predict(self, km: KFMatrices) -> KFMatrices:
        x = self._F @ km.x
        P = self._F @ km.P @ self._F.T + self._Q
        return KFMatrices(x, P)

    def update(self, km: KFMatrices, cx: float, cy: float,
               R: np.ndarray) -> tuple[KFMatrices, np.ndarray]:
        z = np.array([cx, cy])
        y = z - self._H @ km.x
        S = self._H @ km.P @ self._H.T + R
        K = km.P @ self._H.T @ np.linalg.inv(S)
        x_new = km.x + K @ y
        P_new = (self._I - K @ self._H) @ km.P
        return KFMatrices(x_new, P_new), y

    def get_position(self, km: KFMatrices) -> tuple[float, float]:
        return float(km.x[0]), float(km.x[1])

    def get_velocity(self, km: KFMatrices) -> tuple[float, float]:
        return float(km.x[2]), float(km.x[3])


# ============================================================
# Factory
# ============================================================

def build_motion_model(name: str, config: dict) -> ConstantVelocity | ConstantAccel:
    """
    Instantiate a motion model from a name string and config dict.

    Args:
        name:   "constant_velocity" | "constant_accel"
        config: dict with optional KALMAN_PROCESS_NOISE key

    Returns:
        A concrete MotionModel instance.
    """
    q = config.get("KALMAN_PROCESS_NOISE", 2.0)
    name = name.lower().strip()
    if name in ("constant_velocity", "cv"):
        return ConstantVelocity(process_noise=q)
    elif name in ("constant_accel", "constant_acceleration", "ca"):
        return ConstantAccel(process_noise=q)
    else:
        raise ValueError(
            f"Unknown motion model '{name}'. "
            f"Choose from: constant_velocity, constant_accel"
        )
