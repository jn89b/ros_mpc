"""Experimental navigation-setpoint MPC; ENU, optional horizontal wind, positive climb/left turn.

Response constants are hypotheses for offline study, not aircraft calibration.
"""
from dataclasses import dataclass
from math import isfinite, pi

import casadi as ca
import numpy as np
from optitraj import CasadiModel
from optitraj.utils.data_container import MPCParams

from .directional import DirectionalConfig, DirectionalController, DirectionalProblem
from .camera import geometry


def angle_error(command, direction):
    return ca.atan2(ca.sin(command-direction), ca.cos(command-direction))


def relative_velocity_cost(state):
    """Squared ENU ground-relative velocity, normalized by (1 m/s)^2."""
    ground_velocity, _ = wind_kinematics(state)
    return ca.sumsqr(ground_velocity-state[13:16])


def following_position_cost(state, camera, range_m, route_course,
                            frame="target_track", pitch_bias_rad=0.):
    """Follow a payload viewpoint in the target-motion frame (level-body reference).

    Actual payload origin includes measured/predicted attitude and nose offset.
    target_track preserves the historical level-body target-course reference.
    payload_attitude uses predicted air heading, bank and corrected optical pitch.
    The target-course fallback is deterministic for zero horizontal target speed.
    """
    if frame not in ("target_track", "payload_attitude"):
        raise ValueError("unsupported following frame")
    if camera.coverage_pattern == "azimuth_omni" and frame != "payload_attitude":
        raise ValueError("ring following requires payload_attitude frame")
    if frame == "payload_attitude":
        # Keep the physical nose origin separate from the optical pitch correction.
        origin = payload_origin(attitude_state(state, True), camera.offset_forward_m)
        optical = attitude_state(state, True, pitch_bias_rad)
        optical[:3] = origin - (payload_origin(optical, camera.offset_forward_m) - optical[:3])
        depth = geometry(optical, state[10:13], camera)[0][0]
        # ||target-origin-range*boresight||²; depth uses full bank/pitch/air heading.
        return ca.sumsqr(state[10:13]-origin) + range_m**2 - 2*range_m*depth
    heading = ca.if_else(ca.sumsqr(state[13:15]) > 1e-8,
                         ca.atan2(state[14], state[13]), route_course)
    azimuth = heading + np.radians(camera.azimuth_deg)
    elevation = np.radians(camera.elevation_deg)
    boresight = ca.vertcat(ca.cos(elevation)*ca.cos(azimuth),
                           ca.cos(elevation)*ca.sin(azimuth), ca.sin(elevation))
    desired_origin = state[10:13]-range_m*boresight
    origin = payload_origin(attitude_state(state, True), camera.offset_forward_m)
    return ca.sumsqr(origin-desired_origin)


def range_occupancy(squared_range, maximum_range):
    """Smooth range-only dwell score; 0.5 at the optical boundary."""
    return .5 * (1 + ca.tanh((maximum_range**2-squared_range) / (0.2*maximum_range**2)))



def payload_origin(state, offset_forward_m):
    """Payload origin in ENU from the attitude-model state; no Euler interpolation."""
    pitch, heading = state[4], state[5]
    forward = ca.vertcat(ca.cos(pitch)*ca.cos(heading),
                         ca.cos(pitch)*ca.sin(heading), ca.sin(pitch))
    return state[:3] + offset_forward_m*forward


def midpoint_range_occupancy(start, end, target, maximum_range, end_target=None):
    """Four-midpoint quadrature along a payload-origin chord, not aircraft dynamics."""
    delta_target = 0. if end_target is None else end_target-target
    return sum(range_occupancy(ca.sumsqr(target+fraction*delta_target-(start+fraction*(end-start)))+1e-8,
                               maximum_range)
               for fraction in (.125, .375, .625, .875)) / 4


def visible_alignment_score(state, target, camera, reference_deg):
    """Soft usable-view score times an angular kernel; 1/e at the reference."""
    margins, visibility, distance = geometry(state, target, camera)
    cosine_error = 1-margins[0]/distance
    scale = 2*np.sin(np.radians(reference_deg)/2)**2
    return visibility*ca.exp(-cosine_error/scale)


def midpoint_visible_occupancy(start_state, end_state, target, camera, alignment_reference_deg=None, end_target=None):
    """Joint range/frustum score along the origin chord and shortest Euler arcs.

    Attitudes stay within the model's modest bank/pitch envelope. This is
    quadrature between prediction knots, not additional dynamic integration.
    """
    start = payload_origin(start_state, camera.offset_forward_m)
    end = payload_origin(end_state, camera.offset_forward_m)
    score = 0.
    for fraction in (.125, .375, .625, .875):
        angles = start_state[3:6] + fraction*angle_error(end_state[3:6], start_state[3:6])
        state = ca.vertcat(start+fraction*(end-start), angles, start_state[6])
        # geometry() adds the nose offset; position here is the aircraft origin.
        state[:3] -= payload_origin(state, camera.offset_forward_m)-state[:3]
        point = target if end_target is None else target+fraction*(end_target-target)
        score += (geometry(state, point, camera)[1] if alignment_reference_deg is None else
                  visible_alignment_score(state, point, camera, alignment_reference_deg))
    return score/4


def flythrough_payload_active(measured_position, target, route_course, maximum_range):
    """Finish observation after passing the range window along the route.

    This parameter-only switch is constant during a solve. It does not let the
    optimizer switch off its cost by selecting a future state or command.
    """
    along = ca.dot(measured_position[:2]-target[:2],
                   ca.vertcat(ca.cos(route_course), ca.sin(route_course)))
    return ca.if_else(along > maximum_range, 0., 1.)


def projected_pole_distance_lower_bound_squared(position, velocity, top, radius, height,
                                                horizon_s=2.):
    """Conservative distance along one segment to a capsule enclosing the pole.

    The pole axis is a vertical segment. Its closest distance to the moving
    point occurs at an endpoint or a stationary point in one of three regions:
    above the top, beside the axis, or below the bottom. Evaluate all three
    stationary times, clipped to the motion segment, with the actual cap gap.
    Inflating the axis by the pole radius encloses the finite cylinder, adding
    at most one pole radius of conservatism over its flat top/bottom.
    """
    delta = position-top
    speed_squared = ca.fmax(ca.sumsqr(velocity),1e-12)
    times = [-ca.dot(delta[:2],velocity[:2])/ca.fmax(ca.sumsqr(velocity[:2]),1e-12),
             -ca.dot(delta,velocity)/speed_squared,
             -ca.dot(delta+ca.DM([0.,0.,height]),velocity)/speed_squared]
    distances = []
    for candidate in times:
        t = ca.fmin(horizon_s,ca.fmax(0.,candidate))
        point = delta+t*velocity
        cap_gap = ca.fmax(0.,ca.fmax(point[2],-height-point[2]))
        distances.append(ca.sumsqr(point[:2])+cap_gap**2)
    squared = ca.fmin(distances[0],ca.fmin(distances[1],distances[2]))
    axis_distance = ca.sqrt(squared+1e-12)-1e-6
    return ca.fmax(axis_distance-radius,0.)**2


def projected_sphere_distance_squared(relative_position, relative_velocity, horizon_s=2.):
    """Closest squared center distance using relative motion, including target speed."""
    t = ca.fmin(horizon_s,ca.fmax(0.,-ca.dot(relative_position,relative_velocity)/
                               ca.fmax(ca.sumsqr(relative_velocity),1e-12)))
    return ca.sumsqr(relative_position+t*relative_velocity)


def navigation_segment_padding(config):
    """Bound model/chord deviation by max acceleration * dt²/8.

    Bounds apply to the continuous kinematic model within its state envelope;
    they are not a guarantee for the measured aircraft or numerical integration.
    """
    c = config
    climb = c.minimum_speed_mps*np.sin(c.max_pitch_rad)
    vertical_acceleration = (c.maximum_climb_rate_mps+climb)/c.climb_time_constant_s
    horizontal_min = np.sqrt(c.minimum_speed_mps**2-climb**2)
    tangential = (c.maximum_speed_mps*c.maximum_acceleration_mps2+
                  climb*vertical_acceleration)/horizontal_min
    lateral = 9.81*np.tan(c.max_roll_rad) if c.bank_lag else c.maximum_speed_mps*c.maximum_turn_rate_rad_s
    acceleration = np.sqrt(tangential**2+lateral**2+vertical_acceleration**2)
    return float(acceleration*c.dt_s**2/8 + .001)


@dataclass(frozen=True)
class NavigationConfig(DirectionalConfig):
    objective_mode: str = "tracking"
    navigation_moving_target: bool = False
    navigation_wind_compensation: bool = False
    navigation_reduce_heading_state: bool = False
    navigation_control_blocks: str = ""
    navigation_guard_projection: bool = False
    navigation_payload_flythrough: bool = False
    navigation_dwell_weight: float = 0.0
    navigation_dwell_integration: str = "endpoint"
    navigation_dwell_mode: str = "range"
    navigation_alignment_weight: float = 0.0
    navigation_alignment_reference_deg: float = 10.0
    navigation_payload_pitch_bias_deg: float = 0.0
    navigation_altitude_control_weight: float = 0.0
    navigation_cruise_speed_weight: float = 0.0
    navigation_relative_velocity_weight: float = 0.0
    navigation_follow_position_weight: float = 0.0
    navigation_follow_range_m: float = 8.0
    navigation_follow_frame: str = "target_track"
    navigation_command_speed_reserve_mps: float = 0.0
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
        if type(self.navigation_moving_target) is not bool:
            raise ValueError('navigation_moving_target must be boolean')
        if self.navigation_moving_target and (not self.navigation_wind_compensation or
                self.target_exclusion is None or self.target_exclusion.get('geometry') != 'sphere'):
            raise ValueError('moving target requires wind compensation and sphere exclusion')
        if self.navigation_moving_target and self.navigation_payload_flythrough:
            raise ValueError('moving target following does not use flythrough exit')
        if type(self.navigation_wind_compensation) is not bool:
            raise ValueError('navigation_wind_compensation must be boolean')
        if self.navigation_wind_compensation and not self.bank_lag:
            raise ValueError('wind compensation requires bank_lag')
        if self.navigation_wind_compensation and not self.navigation_guard_projection:
            raise ValueError('wind compensation requires guard projection for swept clearance')
        if type(self.navigation_guard_projection) is not bool:
            raise ValueError('navigation_guard_projection must be boolean')
        if type(self.navigation_payload_flythrough) is not bool:
            raise ValueError('navigation_payload_flythrough must be boolean')
        super().__post_init__()
        if self.navigation_dwell_integration not in ("endpoint", "midpoint4"):
            raise ValueError("navigation_dwell_integration must be endpoint or midpoint4")
        if self.navigation_dwell_mode not in ("range", "range_fov"):
            raise ValueError("navigation_dwell_mode must be range or range_fov")
        if not isfinite(self.navigation_dwell_weight) or self.navigation_dwell_weight < 0:
            raise ValueError('navigation_dwell_weight must be finite and nonnegative')
        if (not isfinite(self.navigation_alignment_weight) or self.navigation_alignment_weight < 0
                or isinstance(self.navigation_alignment_weight, bool)):
            raise ValueError('navigation_alignment_weight must be finite and nonnegative')
        if (not isfinite(self.navigation_alignment_reference_deg)
                or not 0 < self.navigation_alignment_reference_deg < 180
                or isinstance(self.navigation_alignment_reference_deg, bool)):
            raise ValueError('navigation_alignment_reference_deg must be in (0, 180)')
        if (not isfinite(self.navigation_payload_pitch_bias_deg)
                or abs(self.navigation_payload_pitch_bias_deg) > 15
                or isinstance(self.navigation_payload_pitch_bias_deg, bool)):
            raise ValueError('navigation_payload_pitch_bias_deg must be finite and in [-15, 15]')
        if (self.navigation_payload_flythrough or self.navigation_dwell_weight > 0
                or self.navigation_alignment_weight > 0) and (
                self.objective_mode != 'range_boresight' or self.camera is None):
            raise ValueError('payload flythrough/dwell requires a range_boresight payload')
        if self.navigation_guard_projection and (
                self.target_exclusion is None or
                self.target_exclusion.get('geometry') != ('sphere' if self.navigation_moving_target else 'finite_cylinder')):
            raise ValueError('guard projection requires finite_cylinder, or sphere for a moving target')
        if type(self.navigation_reduce_heading_state) is not bool:
            raise ValueError('navigation_reduce_heading_state must be boolean')
        if self.navigation_reduce_heading_state and not self.bank_lag:
            raise ValueError('heading reduction requires bank_lag')
        control_blocks(self.navigation_control_blocks, self.horizon)
        weight = self.navigation_altitude_control_weight
        if isinstance(weight, bool) or not isfinite(weight) or weight < 0:
            raise ValueError("navigation_altitude_control_weight must be finite and nonnegative")
        weight = self.navigation_cruise_speed_weight
        if isinstance(weight, bool) or not isfinite(weight) or weight < 0:
            raise ValueError('navigation_cruise_speed_weight must be finite and nonnegative')
        weight = self.navigation_relative_velocity_weight
        if isinstance(weight, bool) or not isfinite(weight) or weight < 0:
            raise ValueError('navigation_relative_velocity_weight must be finite and nonnegative')
        if weight > 0 and not self.navigation_moving_target:
            raise ValueError('relative velocity cost requires moving target mode')
        if self.navigation_follow_frame not in ("target_track", "payload_attitude"):
            raise ValueError('navigation_follow_frame must be target_track or payload_attitude')
        if self.navigation_follow_frame == "payload_attitude" and not self.navigation_moving_target:
            raise ValueError('payload-attitude following requires moving target mode')
        weight = self.navigation_follow_position_weight
        if isinstance(weight, bool) or not isfinite(weight) or weight < 0:
            raise ValueError('navigation_follow_position_weight must be finite and nonnegative')
        distance = self.navigation_follow_range_m
        if isinstance(distance, bool) or not isfinite(distance) or distance <= 0:
            raise ValueError('navigation_follow_range_m must be finite and positive')
        reserve = self.navigation_command_speed_reserve_mps
        if (isinstance(reserve, bool) or not isfinite(reserve) or
                not 0 <= reserve < self.maximum_speed_mps-self.minimum_speed_mps):
            raise ValueError('navigation_command_speed_reserve_mps must fit within speed bounds')
        if (weight > 0 or reserve > 0) and not self.navigation_moving_target:
            raise ValueError('following position and command reserve require moving target mode')
        if weight > 0:
            if self.objective_mode != 'range_boresight' or self.camera is None:
                raise ValueError('following position requires a payload objective')
            from .camera import CameraConfig, TargetExclusionConfig
            camera = CameraConfig(**self.camera)
            if camera.coverage_pattern == 'azimuth_omni' and self.navigation_follow_frame != 'payload_attitude':
                raise ValueError('ring following requires payload_attitude frame')
            exclusion = TargetExclusionConfig(**self.target_exclusion)
            clearance = exclusion.target_radius_m+exclusion.aircraft_radius_m+exclusion.clearance_margin_m
            if not clearance+abs(camera.offset_forward_m) < distance <= camera.maximum_range_m:
                raise ValueError('following range must exceed exclusion distance and be within payload range')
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
            # Historical: measured heading minus course. With wind enabled:
            # residual body heading minus wind-triangle air heading (zero from
            # the no-sideslip estimator). Refreshed before each solve.
            state_limits['heading_offset'] = {'min': -pi, 'max': pi}
        if c.navigation_wind_compensation:
            limit = c.minimum_speed_mps*np.cos(c.max_pitch_rad)-5.
            state_limits['wind_east'] = {'min': -limit, 'max': limit}
            state_limits['wind_north'] = {'min': -limit, 'max': limit}
        if c.navigation_moving_target:
            for name in ('target_x', 'target_y', 'target_z', 'target_vx', 'target_vy', 'target_vz'):
                state_limits[name] = {'min': -np.inf, 'max': np.inf}
        self.set_state_limits(state_limits)
        self.set_control_limits({
            "direction_cmd": {"min": -pi, "max": pi},
            "altitude_cmd": {"min": c.minimum_altitude_m, "max": c.maximum_altitude_m},
            "airspeed_cmd": {"min": c.minimum_speed_mps+c.navigation_command_speed_reserve_mps, "max": c.maximum_speed_mps},
        })

    def define_states(self):
        self.n_states = 16 if self.config.navigation_moving_target else (10 if self.config.navigation_wind_compensation else (8 if self.config.bank_lag else 7))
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
        if c.navigation_wind_compensation:
            velocity, air_heading = wind_kinematics(self.states)
            ground_speed = ca.sqrt(ca.sumsqr(velocity[:2]))
            course_rate = 9.81*ca.tan(rate)*ca.cos(air_heading-direction)/ground_speed
        else:
            velocity = ca.vertcat(horizontal_speed*ca.cos(direction),
                                  horizontal_speed*ca.sin(direction), climb)
        requested_climb = bound((altitude_cmd-z) / c.altitude_time_constant_s, climb_limit)
        acceleration = bound(
            (speed_cmd-speed) / c.navigation_speed_time_constant_s,
            c.maximum_acceleration_mps2,
        )
        climb_acceleration = (requested_climb-climb) / c.climb_time_constant_s
        if c.navigation_wind_compensation:
            # Changing airspeed/climb also rotates ground course in crosswind.
            horizontal_acceleration = (speed*acceleration-climb*climb_acceleration)/horizontal_speed
            course_rate += horizontal_acceleration*ca.sin(air_heading-direction)/ground_speed
        derivative = ca.vertcat(
            velocity,
            response,
            climb_acceleration,
            course_rate,
            acceleration,
        )
        if c.bank_lag:
            derivative = ca.vertcat(derivative, 0.)
        if c.navigation_wind_compensation:
            derivative = ca.vertcat(derivative, 0., 0.)
        if c.navigation_moving_target:
            derivative = ca.vertcat(derivative, self.states[13:16], 0., 0., 0.)
        self.function = ca.Function(
            "navigation_dynamics", [self.states, self.controls], [derivative]
        )


def wind_kinematics(state):
    """Ground-course state -> ground velocity and air heading, steady horizontal wind.

    The adapter bounds wind magnitude so every allowed airspeed/climb has >=5 m/s
    forward ground speed on every course. fmax only protects invalid NLP iterates.
    Vertical wind and sideslip are not estimated by this model.
    """
    course, speed, climb = state[5], state[6], state[4]
    along = ca.vertcat(ca.cos(course), ca.sin(course))
    wind = state[8:10]
    cross = -ca.sin(course)*wind[0]+ca.cos(course)*wind[1]
    forward_air = ca.sqrt(ca.fmax(speed**2-climb**2-cross**2, 1e-6))
    ground_speed = ca.dot(wind, along)+forward_air
    horizontal = ground_speed*along
    air = horizontal-wind
    return ca.vertcat(horizontal, climb), ca.atan2(air[1], air[0])


def attitude_state(state, bank_lag=False, pitch_bias_rad=0.):
    """Approximate coordinated bank; optional body-pitch bias affects payload IO only."""
    bank = state[3] if bank_lag else ca.atan(state[6]*state[3]/9.81)
    heading = state[5]+state[7] if bank_lag else state[5]
    if state.shape[0] >= 10:
        heading = wind_kinematics(state)[1]+state[7]
    return ca.vertcat(state[:3], bank, ca.asin(state[4]/state[6])+pitch_bias_rad, heading, state[6])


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

    Heading offset and optional wind equal measured parameters at every knot.
    Wind is always eliminated, adding no optimization variables. Controls are shared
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
        frozen = ({7} if reduce_heading else set()) | ({8, 9} if problem.config.navigation_wind_compensation else set())
        if problem.config.navigation_moving_target:
            frozen |= set(range(10,16))
        self.indices = [i for i in range(state_count) if i % n not in frozen]
        self.indices += [state_count + 3*k + j for k in starts for j in range(3)]
        lookup = {full: reduced for reduced, full in enumerate(self.indices)}
        z = ca.MX.sym('reduced_navigation', len(self.indices))
        def expand_state(i):
            component, knot = i % n, i // n
            if problem.config.navigation_moving_target and 10 <= component < 13:
                return problem.P[component]+knot*problem.dt*problem.P[component+3]
            return problem.P[component] if component in frozen else z[lookup[i]]
        expanded = [expand_state(i) for i in range(state_count)]
        for start, length in zip(starts, blocks):
            for _ in range(length):
                expanded.extend(z[lookup[state_count + 3*start + j]] for j in range(3))
        full = ca.vertcat(*expanded)
        self.constraint_indices = [i for i in range(problem.g.numel())
            if not (i < problem.equality_count and i % n in frozen)]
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
        super().__init__(params, model, None if config.navigation_guard_projection else target_exclusion)
        if config.navigation_guard_projection:
            target = self.P[model.n_states:model.n_states+3] + ca.DM(target_exclusion.offset)
            # Swept capsule constraints replace speed-based knot padding in this
            # opt-in model. Include a continuous-model acceleration/chord bound.
            # This does not compensate for aircraft/model mismatch.
            # 1 mm covers the guard's conservative finite-search error
            # (<0.14 mm at 30 m/s) and the 1e-4 squared-residual tolerance.
            buffer = target_exclusion.aircraft_radius_m + target_exclusion.clearance_margin_m + .001
            segment_buffer = target_exclusion.aircraft_radius_m + target_exclusion.clearance_margin_m + navigation_segment_padding(config)
            for k in range(self.N):
                if config.navigation_moving_target:
                    relative = self.X[:3,k]-self.X[10:13,k]
                    delta = self.X[:3,k+1]-self.X[10:13,k+1]-relative
                    distance = projected_sphere_distance_squared(relative, delta, horizon_s=1.)
                    self.g = ca.vertcat(self.g, distance-(segment_buffer+target_exclusion.target_radius_m)**2)
                    continue
                delta = self.X[:3,k+1]-self.X[:3,k]
                distance = projected_pole_distance_lower_bound_squared(self.X[:3,k],delta,target,
                    target_exclusion.target_radius_m,target_exclusion.target_height_m,horizon_s=1.)
                self.g = ca.vertcat(self.g,distance-segment_buffer**2)
            for k in range(self.N + 1):
                state = self.X[:, k]
                horizontal_speed = ca.sqrt(state[6]**2 - state[4]**2)
                velocity = ca.vertcat(horizontal_speed*ca.cos(state[5]),
                                      horizontal_speed*ca.sin(state[5]), state[4])
                if config.navigation_wind_compensation:
                    velocity = wind_kinematics(state)[0]
                if config.navigation_moving_target:
                    distance = projected_sphere_distance_squared(state[:3]-state[10:13],velocity-state[13:16])
                    self.g = ca.vertcat(self.g,distance-(buffer+target_exclusion.target_radius_m)**2)
                    continue
                residual = projected_pole_distance_lower_bound_squared(state[:3], velocity, target,
                    target_exclusion.target_radius_m, target_exclusion.target_height_m) - buffer**2
                self.g = ca.vertcat(self.g, residual)

    def init_solver(self, cost_fn, solver_opts=None, max_wall_time_sec=3.):
        if (self.config.navigation_reduce_heading_state or self.config.navigation_control_blocks
                or self.config.navigation_wind_compensation):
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
        payload_active = 1.
        if c.navigation_payload_flythrough:
            payload_active = flythrough_payload_active(self.P[:3], goal[:3]+self.camera.offset,
                                                       goal[5], self.camera.maximum_range_m)
        def payload_target(k):
            return self.X[10:13,k] if c.navigation_moving_target else goal[:3]+self.camera.offset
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
            if c.navigation_altitude_control_weight > 0:
                total += c.navigation_altitude_control_weight * trim_error[1]**2
                trim_error[1] = 0.  # Replace the shared altitude term; keep course tuning independent.
            slew = ca.vertcat(angle_error(u[0], previous[0]), (u[1]-previous[1])/100,
                             (u[2]-previous[2])/(c.maximum_speed_mps-c.minimum_speed_mps))
            total += (w.waypoint_weight * tracking
                      + w.control_weight * ca.sumsqr(trim_error)
                      + w.slew_weight * ca.sumsqr(slew))
            previous = u
            if c.navigation_relative_velocity_weight > 0:
                total += c.navigation_relative_velocity_weight * relative_velocity_cost(self.X[:, k+1])
            if c.navigation_follow_position_weight > 0:
                total += c.navigation_follow_position_weight * following_position_cost(
                    self.X[:, k+1], self.camera, c.navigation_follow_range_m, goal[5],
                    c.navigation_follow_frame, np.radians(c.navigation_payload_pitch_bias_deg))
            if self.camera is not None and c.objective_mode == "range_boresight":
                distance, boresight, violation = payload_terms(
                    attitude_state(self.X[:, k+1], c.bank_lag, np.radians(c.navigation_payload_pitch_bias_deg)), payload_target(k+1), self.camera
                )
                # Historical range-only reward remains the default.
                dwell = range_occupancy(distance*self.camera.maximum_range_m**2,
                                        self.camera.maximum_range_m)
                if c.navigation_dwell_integration == 'midpoint4':
                    start = payload_origin(attitude_state(self.X[:, k], c.bank_lag, np.radians(c.navigation_payload_pitch_bias_deg)),
                                           self.camera.offset_forward_m)
                    end = payload_origin(attitude_state(self.X[:, k+1], c.bank_lag, np.radians(c.navigation_payload_pitch_bias_deg)),
                                         self.camera.offset_forward_m)
                    dwell = midpoint_range_occupancy(start, end, payload_target(k),
                                                     self.camera.maximum_range_m, payload_target(k+1))
                if c.navigation_dwell_mode == 'range_fov':
                    target = payload_target(k+1)
                    dwell = geometry(attitude_state(self.X[:, k+1], c.bank_lag, np.radians(c.navigation_payload_pitch_bias_deg)), target, self.camera)[1]
                    if c.navigation_dwell_integration == 'midpoint4':
                        dwell = midpoint_visible_occupancy(
                            attitude_state(self.X[:, k], c.bank_lag, np.radians(c.navigation_payload_pitch_bias_deg)),
                            attitude_state(self.X[:, k+1], c.bank_lag, np.radians(c.navigation_payload_pitch_bias_deg)), payload_target(k), self.camera, end_target=target)
                alignment = 0.
                if c.navigation_alignment_weight > 0:
                    target = payload_target(k+1)
                    start_state = attitude_state(self.X[:, k], c.bank_lag,
                                                 np.radians(c.navigation_payload_pitch_bias_deg))
                    end_state = attitude_state(self.X[:, k+1], c.bank_lag,
                                               np.radians(c.navigation_payload_pitch_bias_deg))
                    alignment = visible_alignment_score(end_state, target, self.camera,
                                                        c.navigation_alignment_reference_deg)
                    if c.navigation_dwell_integration == 'midpoint4':
                        alignment = midpoint_visible_occupancy(start_state, end_state, payload_target(k),
                            self.camera, c.navigation_alignment_reference_deg, end_target=target)
                total += payload_active * (w.range_weight * distance
                          + w.boresight_weight * boresight
                          + w.range_violation_weight * violation
                          - c.navigation_dwell_weight * dwell
                          - c.navigation_alignment_weight * alignment)
        return total/self.N


class NavigationController(DirectionalController):
    def _solve(self, state, target, previous_control):
        if self.config.navigation_wind_compensation:
            values = np.asarray(state, dtype=float)
            limit = self.config.minimum_speed_mps*np.cos(self.config.max_pitch_rad)-5.
            if values.shape != (self.model.n_states,) or not np.isfinite(values).all() or np.linalg.norm(values[8:10]) > limit:
                raise ValueError('wind estimate exceeds all-course ground-speed envelope')
        return super()._solve(state, target, previous_control)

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
