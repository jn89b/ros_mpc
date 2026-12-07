"""Experimental navigation-setpoint MPC; ENU, zero wind, positive climb/left turn.

Response constants are hypotheses for offline study, not aircraft calibration.
"""
from dataclasses import dataclass
from math import isfinite, pi

import casadi as ca
import numpy as np
from optitraj import CasadiModel
from optitraj.utils.data_container import MPCParams

from .directional import DirectionalConfig, DirectionalController, DirectionalProblem


def angle_error(command, direction):
    return ca.atan2(ca.sin(command-direction), ca.cos(command-direction))


@dataclass(frozen=True)
class NavigationConfig(DirectionalConfig):
    objective_mode: str = "tracking"
    navigation_cruise_speed_weight: float = 0.0
    bank_lag: bool = False
    bank_time_constant_s: float = 0.5
    course_bank_gain: float = 0.8726646259971648  # 5000 centidegrees/radian
    lateral_acceleration_limit_mps2: float = 4.0
    direction_time_constant_s: float = 2.0
    turn_rate_time_constant_s: float = 0.5
    altitude_time_constant_s: float = 5.0
    climb_time_constant_s: float = 1.0
    navigation_speed_time_constant_s: float = 2.0
    maximum_turn_rate_rad_s: float = 0.25
    maximum_climb_rate_mps: float = 3.0
    maximum_acceleration_mps2: float = 2.0

    def __post_init__(self):
        super().__post_init__()
        weight = self.navigation_cruise_speed_weight
        if isinstance(weight, bool) or not isfinite(weight) or weight < 0:
            raise ValueError('navigation_cruise_speed_weight must be finite and nonnegative')
        if type(self.bank_lag) is not bool:
            raise ValueError('bank_lag must be boolean')
        if self.objective_mode == "legacy":
            raise ValueError("navigation objective must be tracking or range_boresight")
        for name in ("bank_time_constant_s", "course_bank_gain", "lateral_acceleration_limit_mps2",
                     "direction_time_constant_s", "turn_rate_time_constant_s",
                     "altitude_time_constant_s", "climb_time_constant_s",
                     "navigation_speed_time_constant_s", "maximum_turn_rate_rad_s",
                     "maximum_climb_rate_mps", "maximum_acceleration_mps2"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isfinite(value) or value <= 0:
                raise ValueError(name + " must be finite and positive")
            if "time_constant" in name and value <= self.dt_s / 2.785:
                raise ValueError(name + " must be > dt_s / 2.785")
        if self.maximum_climb_rate_mps >= self.minimum_speed_mps:
            raise ValueError("climb rate must be below minimum airspeed")
        if self.lateral_acceleration_limit_mps2 > 9.81:
            raise ValueError('lateral acceleration limit must be <=9.81 m/s2')


class NavigationModel(CasadiModel):
    def __init__(self, config):
        self.config = config
        self.define_states()
        self.define_controls()
        c = config
        # Conservative bounds maintain the configured predicted attitude envelope.
        self.turn_limit = min(c.maximum_turn_rate_rad_s,
                              9.81*np.tan(c.max_roll_rad)/c.maximum_speed_mps)
        self.bank_command_limit = min(c.max_roll_rad, np.arctan(c.lateral_acceleration_limit_mps2/9.81))
        geometric_climb_limit = c.minimum_speed_mps*np.sin(c.max_pitch_rad)
        self.climb_limit = (geometric_climb_limit if c.bank_lag else
                            min(c.maximum_climb_rate_mps, geometric_climb_limit))
        self.climb_command_limit = min(c.maximum_climb_rate_mps, self.climb_limit)
        self.define_state_space()
        state_limits = {
            "x": {"min": -np.inf, "max": np.inf},
            "y": {"min": -np.inf, "max": np.inf},
            "z": {"min": c.minimum_altitude_m, "max": c.maximum_altitude_m},
            ("bank" if c.bank_lag else "turn_rate"): {
                "min": -c.max_roll_rad if c.bank_lag else -self.turn_limit,
                "max": c.max_roll_rad if c.bank_lag else self.turn_limit},
            "climb_rate": {"min": -self.climb_limit, "max": self.climb_limit},
            "psi": {"min": -np.inf, "max": np.inf},
            "v": {"min": c.minimum_speed_mps, "max": c.maximum_speed_mps},
        }
        if c.bank_lag:
            # Measured heading minus course is held over the short prediction.
            # It is refreshed each solve, not interpreted as yaw/course-rate equality.
            state_limits['heading_offset'] = {'min': -pi, 'max': pi}
        self.set_state_limits(state_limits)
        self.set_control_limits({
            "direction_cmd": {"min": -pi, "max": pi},
            "altitude_cmd": {"min": c.minimum_altitude_m, "max": c.maximum_altitude_m},
            "airspeed_cmd": {"min": c.minimum_speed_mps, "max": c.maximum_speed_mps},
        })

    def define_states(self):
        self.n_states = 8 if self.config.bank_lag else 7
        self.states = ca.SX.sym("navigation_state", self.n_states)

    def define_controls(self):
        self.controls = ca.SX.sym("navigation_control", 3)
        self.n_controls = 3

    def define_state_space(self):
        c = self.config
        _, _, z, rate, climb, direction, speed = ca.vertsplit(self.states[:7])
        direction_cmd, altitude_cmd, speed_cmd = ca.vertsplit(self.controls)
        turn_limit = self.turn_limit
        climb_limit = self.climb_command_limit
        def bound(value, limit):
            return limit * ca.tanh(value / limit)
        horizontal_speed = ca.sqrt(speed**2-climb**2)
        requested_turn = bound(
            angle_error(direction_cmd, direction) / c.direction_time_constant_s,
            turn_limit,
        )
        if c.bank_lag:
            requested_bank = bound(c.course_bank_gain * angle_error(direction_cmd, direction),
                                   self.bank_command_limit)
            response = (requested_bank-rate)/c.bank_time_constant_s
            course_rate = 9.81*ca.tan(rate)/horizontal_speed
        else:
            response = (requested_turn-rate)/c.turn_rate_time_constant_s
            course_rate = rate
        requested_climb = bound((altitude_cmd-z) / c.altitude_time_constant_s, climb_limit)
        acceleration = bound(
            (speed_cmd-speed) / c.navigation_speed_time_constant_s,
            c.maximum_acceleration_mps2,
        )
        derivative = ca.vertcat(
            horizontal_speed * ca.cos(direction),
            horizontal_speed * ca.sin(direction),
            climb,
            response,
            (requested_climb-climb) / c.climb_time_constant_s,
            course_rate,
            acceleration,
        )
        if c.bank_lag:
            derivative = ca.vertcat(derivative, 0.)
        self.function = ca.Function(
            "navigation_dynamics", [self.states, self.controls], [derivative]
        )


def attitude_state(state, bank_lag=False):
    """Approximate coordinated bank and zero-angle-of-attack pitch for payload IO."""
    bank = state[3] if bank_lag else ca.atan(state[6]*state[3]/9.81)
    heading = state[5]+state[7] if bank_lag else state[5]
    return ca.vertcat(state[:3], bank, ca.asin(state[4]/state[6]), heading, state[6])


class NavigationProblem(DirectionalProblem):
    def __init__(self, params, model, config, camera=None, target_exclusion=None):
        self.config = config
        self.camera = camera
        super().__init__(params, model, target_exclusion)

    def _parameter_length(self):
        return 2*self.casadi_model.n_states+3  # measured state, target, previous command

    def solve(self, x0, xF, u0, p=None, *, initial_guess=None):
        if p is None:
            p = np.concatenate([x0, xF, u0])
        return super().solve(x0, xF, u0, p=p, initial_guess=initial_guess)

    def compute_total_cost(self):
        from .payload_objective import PayloadCostConfig, payload_terms
        c = self.config
        w = PayloadCostConfig(**(c.objective_weights or {}))
        n = self.casadi_model.n_states
        goal = self.P[n:2*n]
        previous = self.P[2*n:2*n+3]
        total = 0
        for k in range(self.N):
            u = self.U[:, k]
            tracking = ca.sumsqr((self.X[:3, k+1]-goal[:3])/100)
            trim_error = ca.vertcat(angle_error(u[0], goal[5]), (u[1]-goal[2])/100,
                                    (u[2]-goal[6])/(c.maximum_speed_mps-c.minimum_speed_mps))
            # Replace the legacy speed trim, rather than charging both costs.
            if c.navigation_cruise_speed_weight > 0:
                trim_error = trim_error[:2]
                total += c.navigation_cruise_speed_weight * (u[2]-goal[6])**2
            slew = ca.vertcat(angle_error(u[0], previous[0]), (u[1]-previous[1])/100,
                             (u[2]-previous[2])/(c.maximum_speed_mps-c.minimum_speed_mps))
            total += (w.waypoint_weight * tracking
                      + w.control_weight * ca.sumsqr(trim_error)
                      + w.slew_weight * ca.sumsqr(slew))
            previous = u
            if self.camera is not None and c.objective_mode == "range_boresight":
                distance, boresight, violation = payload_terms(
                    attitude_state(self.X[:, k+1], c.bank_lag), goal[:3]+self.camera.offset, self.camera
                )
                total += (w.range_weight * distance
                          + w.boresight_weight * boresight
                          + w.range_violation_weight * violation)
        return total/self.N


class NavigationController(DirectionalController):
    def __init__(self, config=NavigationConfig()):
        self.config = config
        self.reset()
        self.model = NavigationModel(config)
        from .camera import CameraConfig, TargetExclusionConfig
        self.problem = NavigationProblem(
            MPCParams(Q=np.eye(self.model.n_states), R=np.eye(3), N=config.horizon, dt=config.dt_s),
            self.model, config,
            CameraConfig(**config.camera) if config.camera is not None else None,
            TargetExclusionConfig(**config.target_exclusion) if config.target_exclusion is not None else None)
        self.problem.init_optimization({
            "ipopt": {
                "linear_solver": "mumps",
                "print_level": 0,
                "sb": "yes",
                "max_wall_time": config.solver_budget_s,
                "max_iter": 150,
                "tol": 1e-6,
                "acceptable_tol": 1e-4,
                "bound_relax_factor": 0.0,
            },
            "print_time": False,
            "expand": True,
        })
