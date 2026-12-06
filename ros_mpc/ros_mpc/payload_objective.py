"""Dimensionless, additive costs for the opt-in payload experiment.

No visibility gate multiplies the range or alignment cost: acquisition from
outside the FOV must still have a useful gradient. Clearance stays in constraints.
"""
from dataclasses import dataclass
from math import isfinite

import casadi as ca

from .camera import geometry


@dataclass(frozen=True)
class PayloadCostConfig:
    range_weight: float = 1.0
    boresight_weight: float = 2.0
    waypoint_weight: float = 0.05
    control_weight: float = 0.01
    slew_weight: float = 0.1
    range_violation_weight: float = 10.0

    def __post_init__(self):
        if not all(isfinite(v) and v >= 0 for v in vars(self).values()):
            raise ValueError("payload cost weights must be finite and nonnegative")
        if self.waypoint_weight + self.control_weight + self.slew_weight <= 0:
            raise ValueError("tracking/control cost must have a positive weight")


def payload_terms(state, target, camera):
    margins, _, distance = geometry(state, target, camera)
    # geometry's regularized range keeps the value and gradient finite even at
    # the payload origin. 1-cos(beta) distinguishes targets ahead and behind.
    range_cost = (distance / camera.maximum_range_m) ** 2
    boresight_cost = 1 - margins[0] / distance
    violation_cost = (
        ca.fmax(camera.minimum_range_m - distance, 0) ** 2
        + ca.fmax(distance - camera.maximum_range_m, 0) ** 2
    ) / camera.maximum_range_m ** 2
    return range_cost, boresight_cost, violation_cost


def objective_components(states, controls, parameters, config, camera=None):
    """Return weighted horizon means; P contains measured state and route goal.

Waypoint tracking uses a fixed 100 m scale. Control effort is relative to
level-flight attitude and the requested speed, rather than zero speed. Slew at
the first knot is relative to measured attitude/speed (not last applied command).
The legacy unused yaw-input slot is retained and regularized toward zero.
"""
    weights = PayloadCostConfig(**(config.objective_weights or {}))
    n = config.horizon
    goal = parameters[7:14]
    trim = ca.vertcat(0, 0, 0, goal[6])
    scales = ca.DM([config.max_roll_rad, config.max_pitch_control_rad,
                    ca.pi, config.maximum_speed_mps - config.minimum_speed_mps])
    previous = ca.vertcat(parameters[3], -parameters[4], 0, parameters[6])
    terms = dict(waypoint=0, control=0, slew=0, range=0, boresight=0, range_violation=0)
    for k in range(n):
        terms['waypoint'] += weights.waypoint_weight * ca.sumsqr((states[:3, k+1] - goal[:3]) / 100)
        terms['control'] += weights.control_weight * ca.sumsqr((controls[:, k] - trim) / scales)
        terms['slew'] += weights.slew_weight * ca.sumsqr((controls[:, k] - previous) / scales)
        previous = controls[:, k]
        if camera is not None:
            target = goal[:3] + camera.offset
            distance, boresight, violation = payload_terms(states[:, k+1], target, camera)
            terms['range'] += weights.range_weight * distance
            terms['boresight'] += weights.boresight_weight * boresight
            terms['range_violation'] += weights.range_violation_weight * violation
    return {name: value / n for name, value in terms.items()}
