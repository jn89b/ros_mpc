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


def projected_pole_distance_lower_bound_squared(position, velocity, top, radius, height):
    """Conservative distance to a finite pole over two seconds of straight motion.

    Minimize horizontal and vertical gaps separately. Every segment point has
    at least both gaps, even when their minima occur at different times. Their
    squared sum therefore cannot overestimate the true minimum distance. This
    is exact for level side passes and conservative near a rounded cap edge.
    """
    delta = position - top
    horizontal_velocity = velocity[:2]
    closest_time = ca.fmin(2., ca.fmax(0., -ca.dot(delta[:2], horizontal_velocity) /
                                      ca.fmax(ca.sumsqr(horizontal_velocity), 1e-12)))
    closest_horizontal = delta[:2] + closest_time*horizontal_velocity
    radial = ca.sqrt(ca.sumsqr(closest_horizontal) + 1e-12) - 1e-6
    side_gap = ca.fmax(radial - radius, 0.)
    end_height = delta[2] + 2.*velocity[2]
    # Smooth *outward* interval bounds avoid a derivative jump at zero climb.
    # The 1 cm smoothing scale adds at most 5 mm of conservatism at each cap.
    span = ca.sqrt((end_height-delta[2])**2 + .01**2)
    low = (delta[2] + end_height - span) / 2
    high = (delta[2] + end_height + span) / 2
    cap_gap = ca.fmax(0., ca.fmax(low, -height-high))
    return side_gap**2 + cap_gap**2


@dataclass(frozen=True)
class NavigationConfig(DirectionalConfig):
    objective_mode: str = "tracking"
    navigation_reduce_heading_state: bool = False
    navigation_control_blocks: str = ""
    navigation_guard_projection: bool = False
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
        if type(self.navigation_guard_projection) is not bool:
            raise ValueError('navigation_guard_projection must be boolean')
        super().__post_init__()
        if self.navigation_guard_projection and (
                self.target_exclusion is None or
                self.target_exclusion.get('geometry') != 'finite_cylinder'):
            raise ValueError('guard projection requires finite_cylinder target exclusion')
        if type(self.navigation_reduce_heading_state) is not bool:
            raise ValueError('navigation_reduce_heading_state must be boolean')
        if self.navigation_reduce_heading_state and not self.bank_lag:
            raise ValueError('heading reduction requires bank_lag')
        control_blocks(self.navigation_control_blocks, self.horizon)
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


def control_blocks(value, horizon):
    """Empty text preserves independent commands at every prediction interval."""
    if not isinstance(value, str):
        raise ValueError('navigation_control_blocks must be comma-separated integers')
    if value == "":
        return [1] * horizon
    try:
        blocks = [int(part) for part in value.split(',')]
    except ValueError as error:
        raise ValueError('navigation_control_blocks must be comma-separated integers') from error
    if any(block <= 0 for block in blocks) or sum(blocks) != horizon:
        raise ValueError('navigation_control_blocks must be positive and sum to horizon')
    return blocks


class ReducedNavigationSolver:
    """Compress only the NLP; preserve OptiTraj's full trajectory API and checks.

    Heading offset equals measured P[7] at every knot. Controls are shared
    within blocks. All remaining dynamics and every pole constraint are kept.
    Expanded results are checked by DirectionalController, including eliminated
    heading equalities. No solver tolerance or bound is relaxed here.
    """
    def __init__(self, problem, cost, options):
        n = problem.casadi_model.n_states
        state_count = n * (problem.N + 1)
        blocks = control_blocks(problem.config.navigation_control_blocks, problem.N)
        starts = np.cumsum([0] + blocks[:-1]).tolist()
        reduce_heading = problem.config.navigation_reduce_heading_state
        self.indices = [i for i in range(state_count) if not (reduce_heading and i % n == 7)]
        self.indices += [state_count + 3*k + j for k in starts for j in range(3)]
        lookup = {full: reduced for reduced, full in enumerate(self.indices)}
        z = ca.MX.sym('reduced_navigation', len(self.indices))
        expanded = [problem.P[7] if reduce_heading and i % n == 7 else z[lookup[i]]
                    for i in range(state_count)]
        for start, length in zip(starts, blocks):
            for _ in range(length):
                expanded.extend(z[lookup[state_count + 3*start + j]] for j in range(3))
        full = ca.vertcat(*expanded)
        self.constraint_indices = [i for i in range(problem.g.numel())
            if not (reduce_heading and i < problem.equality_count and i % n == 7)]
        cost_g = ca.Function('full_navigation', [problem.OPT_variables, problem.P],
                             [cost, problem.g])
        reduced_cost, full_g = cost_g(full, problem.P)
        self.expand = ca.Function('expand_navigation', [z, problem.P], [full, full_g])
        self.native = ca.nlpsol('reduced_solver', 'ipopt', dict(
            x=z, p=problem.P, f=reduced_cost, g=full_g[self.constraint_indices]), options)

    def __call__(self, **args):
        reduced = dict(args)
        for key in ('x0', 'lbx', 'ubx'):
            reduced[key] = ca.DM(args[key])[self.indices]
        for key in ('lbg', 'ubg'):
            reduced[key] = ca.DM(args[key])[self.constraint_indices]
        result = self.native(**reduced)
        full, residual = self.expand(result['x'], args['p'])
        # Multipliers belong to the reduced problem; do not expose wrong shapes.
        return dict(x=full, g=residual, f=result['f'])

    def stats(self):
        return self.native.stats()


class NavigationProblem(DirectionalProblem):
    def __init__(self, params, model, config, camera=None, target_exclusion=None):
        self.config = config
        self.camera = camera
        super().__init__(params, model, target_exclusion)
        if config.navigation_guard_projection:
            target = self.P[model.n_states:model.n_states+3] + ca.DM(target_exclusion.offset)
            # Account for the independent SITL guard at each predicted knot.
            # Original padded path constraints remain in DirectionalProblem.
            # This does not compensate for aircraft/model mismatch.
            # 1 mm covers the guard's conservative finite-search error
            # (<0.14 mm at 30 m/s) and the 1e-4 squared-residual tolerance.
            buffer = target_exclusion.aircraft_radius_m + target_exclusion.clearance_margin_m + .001
            for k in range(self.N + 1):
                state = self.X[:, k]
                horizontal_speed = ca.sqrt(state[6]**2 - state[4]**2)
                velocity = ca.vertcat(horizontal_speed*ca.cos(state[5]),
                                      horizontal_speed*ca.sin(state[5]), state[4])
                residual = projected_pole_distance_lower_bound_squared(state[:3], velocity, target,
                    target_exclusion.target_radius_m, target_exclusion.target_height_m) - buffer**2
                self.g = ca.vertcat(self.g, residual)

    def init_solver(self, cost_fn, solver_opts=None, max_wall_time_sec=3.):
        if self.config.navigation_reduce_heading_state or self.config.navigation_control_blocks:
            self.solver = ReducedNavigationSolver(self, cost_fn, solver_opts)
        else:
            super().init_solver(cost_fn, solver_opts, max_wall_time_sec)

    def rollout_initial_guess(self, state, controls):
        # Project shifted controls onto the blocks before rolling out dynamics.
        controls = np.asarray(controls, dtype=float).copy()
        if controls.shape != (3, self.N) or not np.isfinite(controls).all():
            raise ValueError('rollout requires finite controls of model shape')
        start = 0
        for length in control_blocks(self.config.navigation_control_blocks, self.N):
            controls[:, start:start+length] = controls[:, start:start+1]
            start += length
        return super().rollout_initial_guess(state, controls)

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
    def _seed_violation(self, guess, state, target, previous_control):
        states, controls = guess
        residual = np.asarray(self._seed_constraints(
            states, controls, np.r_[state,target,previous_control])).ravel()
        if not (np.isfinite(residual).all() and np.isfinite(states).all() and np.isfinite(controls).all()):
            return float('inf')
        violation = max(0., float(-np.min(residual)))
        for i, limits in enumerate(self.model.state_limits.values()):
            violation = max(violation, float(np.max(limits['min']-states[i])),
                            float(np.max(states[i]-limits['max'])))
        return violation if np.isfinite(violation) else float('inf')

    def _initial_guess(self, state, target, previous_control, now_s):
        guess, mode = super()._initial_guess(state, target, previous_control, now_s)
        if not self.config.navigation_guard_projection or guess is None:
            return guess, mode
        violation = self._seed_violation(guess, state, target, previous_control)
        if violation <= 1e-4:
            return guess, mode
        # An accepted old trajectory need not remain feasible from the latest
        # measurement. Try a route-aligned, level seed before entering IPOPT.
        # This is only an optimizer seed: it never bypasses optimization or gates.
        command = np.array([np.arctan2(np.sin(target[5]),np.cos(target[5])),
                            state[2], np.clip(target[6], self.config.minimum_speed_mps,
                                              self.config.maximum_speed_mps)])
        candidate = self.problem.rollout_initial_guess(
            state, np.repeat(command[:,None], self.config.horizon, axis=1))
        if self._seed_violation(candidate, state, target, previous_control) + 1e-6 < violation:
            return candidate, 'route_rollout'
        return guess, mode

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
        if config.navigation_guard_projection:
            p = self.problem
            self._seed_constraints = ca.Function('seed_constraints', [p.X,p.U,p.P],
                                                 [p.g[p.equality_count:]])
