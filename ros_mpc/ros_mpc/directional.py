"""Directional script's model/objective behind a ROS-independent OptiTraj API.

Model angles: phi positive turns left, theta positive climbs; yaw is ENU.
These are NOT ROS FLU roll/pitch. The stack adapter owns that conversion.
The legacy exponentially weighted cost is intentionally preserved for comparison.
"""

from dataclasses import dataclass
from math import ceil, isfinite, pi
from time import monotonic

import casadi as ca
import numpy as np
from optitraj.mpc.optimization import OptimalControlProblem
from optitraj.utils.data_container import MPCParams

from .models.MathModel import PlaneKinematicModel
from .PlaneOptControl import PlaneOptControl as LegacyProblem


@dataclass(frozen=True)
class DirectionalConfig:
    horizon: int = 15
    dt_s: float = 0.1
    minimum_altitude_m: float = 50.0
    maximum_altitude_m: float = 150.0
    minimum_speed_mps: float = 20.0
    maximum_speed_mps: float = 30.0
    max_roll_rad: float = pi / 4
    max_pitch_rad: float = pi / 12
    max_pitch_control_rad: float = pi / 18
    roll_state_margin_rad: float = 0.0
    pitch_state_margin_rad: float = 0.0
    solver_budget_s: float = 0.04
    camera: dict | None = None
    target_exclusion: dict | None = None
    objective_mode: str = "legacy"
    objective_weights: dict | None = None
    warm_start: bool = True
    roll_time_constant_s: float = 0.2
    pitch_time_constant_s: float = 0.1
    speed_time_constant_s: float = 0.15

    def __post_init__(self):
        for name in ("roll_time_constant_s", "pitch_time_constant_s", "speed_time_constant_s"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
            # RK4's negative-real stability interval ends near -2.78529356.
            # Use a conservative rounded bound; this is not a physical fit test.
            if isfinite(self.dt_s) and value <= self.dt_s / 2.785:
                raise ValueError(f"{name} must be > dt_s / 2.785 for stable RK4 lag integration")
        if type(self.warm_start) is not bool:
            raise ValueError("warm_start must be boolean")
        if type(self.horizon) is not int or self.horizon < 2:
            raise ValueError("MPC horizon must be an integer >= 2")
        if self.objective_mode not in ("legacy", "tracking", "range_boresight"):
            raise ValueError("objective_mode must be legacy, tracking or range_boresight")
        from .payload_objective import PayloadCostConfig
        weights = PayloadCostConfig(**(self.objective_weights or {}))
        if self.objective_mode == "range_boresight":
            if self.camera is None:
                raise ValueError("range_boresight requires payload geometry")
            if weights.range_weight + weights.boresight_weight <= 0:
                raise ValueError("range_boresight requires a positive range or boresight weight")
        if not all(isfinite(v) for k, v in vars(self).items() if k not in ("camera", "target_exclusion", "objective_mode", "objective_weights", "navigation_control_blocks", "navigation_dwell_integration", "navigation_dwell_mode", "navigation_follow_frame")):
            raise ValueError("MPC settings must be finite")
        if self.target_exclusion is not None:
            from .camera import TargetExclusionConfig
            TargetExclusionConfig(**self.target_exclusion)
        if self.camera is not None:
            from .camera import CameraConfig
            CameraConfig(**self.camera)
        if (
            min(
                self.dt_s,
                self.minimum_speed_mps,
                self.max_roll_rad,
                self.max_pitch_rad,
                self.max_pitch_control_rad,
                self.solver_budget_s,
            )
            <= 0
        ):
            raise ValueError("MPC timestep, speed, angles and budget must be positive")
        if (
            self.minimum_altitude_m >= self.maximum_altitude_m
            or self.minimum_speed_mps >= self.maximum_speed_mps
        ):
            raise ValueError("MPC lower limits must be below upper limits")
        if min(self.roll_state_margin_rad, self.pitch_state_margin_rad) < 0:
            raise ValueError("MPC attitude state margins must be nonnegative")
        if max(self.max_roll_rad + self.roll_state_margin_rad,
               self.max_pitch_rad + self.pitch_state_margin_rad) >= pi / 2:
            raise ValueError("MPC attitude state envelope must be below pi/2")
        if (
            max(self.max_roll_rad, self.max_pitch_rad, self.max_pitch_control_rad)
            >= pi / 2
        ):
            raise ValueError("MPC attitude limits must be below pi/2")


class DirectionalProblem(OptimalControlProblem):
    def __init__(self, mpc_params, casadi_model, target_exclusion=None):
        super().__init__(mpc_params, casadi_model)
        self.equality_count = self.g.numel()
        if target_exclusion is not None:
            target = self.P[casadi_model.n_states:casadi_model.n_states+3] + ca.DM(target_exclusion.offset)
            # A speed-bound padding at every knot protects the inter-knot
            # model trajectory: any point is within vmax*dt/2 of a knot.
            radius = target_exclusion.exclusion_radius_m + casadi_model.state_limits['v']['max']*self.dt/2
            dimensions = 2 if target_exclusion.geometry == "vertical_cylinder" else 3
            for k in range(self.N+1):
                if target_exclusion.geometry == "finite_cylinder":
                    from .camera import finite_cylinder_distance_squared
                    distance_squared = finite_cylinder_distance_squared(
                        self.X[:3, k], target, target_exclusion.target_radius_m,
                        target_exclusion.target_height_m)
                    buffer = radius - target_exclusion.target_radius_m
                    residual = distance_squared - buffer**2
                else:
                    residual = ca.sumsqr(self.X[:dimensions,k]-target[:dimensions])-radius**2
                self.g = ca.vertcat(self.g, residual)

    def constraint_bounds(self):
        lower = np.zeros(self.g.numel())
        upper = np.zeros(self.g.numel())
        upper[self.equality_count:] = np.inf
        return lower, upper

    # Reuse the existing expressions verbatim, including the known accumulation
    # defect. Only solver orchestration comes from OptiTraj, not the legacy fork.
    compute_dynamics_cost = LegacyProblem.compute_dynamics_cost
    compute_total_cost = LegacyProblem.compute_total_cost


class CameraProblem(DirectionalProblem):
    def __init__(self, mpc_params, casadi_model, camera, target_exclusion=None):
        self.camera = camera
        super().__init__(mpc_params, casadi_model, target_exclusion)

    def compute_total_cost(self):
        from .camera import geometry
        # Keep the baseline recurrence/relative stage weights, but normalize its
        # scale before adding a camera term in the NEW experimental objective.
        cost = self.compute_dynamics_cost() / (2**self.N - 1)
        target = self.P[7:10] + self.camera.offset
        for k in range(1, self.N + 1):
            _, reward, _ = geometry(self.X[:, k], target, self.camera)
            cost += self.camera.weight * (1 - reward) / self.N
        return cost


class AdditiveProblem(DirectionalProblem):
    """Corrected tracking cost, optionally with direct payload range/alignment."""
    def __init__(self, mpc_params, casadi_model, config, camera=None, target_exclusion=None):
        self.config = config
        self.camera = camera
        super().__init__(mpc_params, casadi_model, target_exclusion)

    def compute_total_cost(self):
        from .payload_objective import objective_components
        return sum(objective_components(self.X, self.U, self.P, self.config, self.camera).values())


def build_model(config: DirectionalConfig) -> PlaneKinematicModel:
    model = PlaneKinematicModel(
        dt_val=config.dt_s,
        tau_phi=config.roll_time_constant_s,
        tau_theta=config.pitch_time_constant_s,
        tau_v=config.speed_time_constant_s,
    )
    model.set_control_limits(
        {
            "u_phi": {"min": -config.max_roll_rad, "max": config.max_roll_rad},
            "u_theta": {
                "min": -config.max_pitch_control_rad,
                "max": config.max_pitch_control_rad,
            },
            "u_psi": {"min": -pi, "max": pi},
            "v_cmd": {"min": config.minimum_speed_mps, "max": config.maximum_speed_mps},
        }
    )
    model.set_state_limits(
        {
            "x": {"min": -np.inf, "max": np.inf},
            "y": {"min": -np.inf, "max": np.inf},
            "z": {"min": config.minimum_altitude_m, "max": config.maximum_altitude_m},
            "phi": {"min": -(config.max_roll_rad + config.roll_state_margin_rad),
                    "max": config.max_roll_rad + config.roll_state_margin_rad},
            "theta": {"min": -(config.max_pitch_rad + config.pitch_state_margin_rad),
                      "max": config.max_pitch_rad + config.pitch_state_margin_rad},
            "psi": {"min": -pi, "max": pi},
            "v": {"min": config.minimum_speed_mps, "max": config.maximum_speed_mps},
        }
    )
    return model


def select_reference(solution, elapsed_s: float, dt_s: float):
    """First prediction at/after elapsed time; never extrapolate past the horizon."""
    if not isfinite(elapsed_s) or elapsed_s < 0 or not isfinite(dt_s) or dt_s <= 0:
        raise ValueError("invalid prediction time")
    index = max(1, ceil(elapsed_s / dt_s))
    values = tuple(
        float(solution["states"][key][index]) for key in ("phi", "theta", "psi", "v")
    )
    if not all(isfinite(v) for v in values):
        raise ValueError("nonfinite MPC reference")
    return values


class DirectionalController:
    def __init__(self, config=DirectionalConfig()):
        self.config = config
        self.reset()
        self.model = build_model(config)
        problem_class = DirectionalProblem
        extra = {}
        if config.target_exclusion is not None:
            from .camera import TargetExclusionConfig
            extra['target_exclusion'] = TargetExclusionConfig(**config.target_exclusion)
        if config.camera is not None:
            from .camera import CameraConfig
            problem_class = CameraProblem
            extra["camera"] = CameraConfig(**config.camera)
        if config.objective_mode != "legacy":
            problem_class = AdditiveProblem
            extra['config'] = config
            if config.objective_mode == "tracking":
                extra.pop('camera', None)
        self.problem = problem_class(
            MPCParams(
                Q=np.diag([1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]),
                R=np.diag([0.25, 0.25, 0.25, 1.0]),
                N=config.horizon,
                dt=config.dt_s,
            ),
            self.model,
            **extra,
        )
        self.problem.init_optimization(
            {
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
            }
        )

    def reset(self):
        """Discard the seed after input loss, route changes or rejected solves."""
        self._warm_controls = None
        self._warm_target = None
        self._warm_started_s = None

    def _initial_guess(self, state, target, previous_control, now_s):
        if not self.config.warm_start:
            return None, "disabled"
        age = (now_s - self._warm_started_s
               if self._warm_started_s is not None else float("inf"))
        reusable = (self._warm_controls is not None
                    and np.array_equal(target, self._warm_target)
                    and 0 <= age < self.config.horizon*self.config.dt_s)
        if reusable:
            # Shift by elapsed time, not one whole 100-ms knot per 30-Hz call.
            indices = np.minimum(
                np.floor(age/self.config.dt_s + np.arange(self.config.horizon)).astype(int),
                self.config.horizon-1)
            controls = self._warm_controls[:, indices].copy()
            mode = "shifted"
        else:
            self.reset()
            controls = np.repeat(previous_control[:, None], self.config.horizon, axis=1)
            mode = "rollout"
        for i, limits in enumerate(self.model.control_limits.values()):
            controls[i] = np.clip(controls[i], limits["min"], limits["max"])
        return self.problem.rollout_initial_guess(state, controls), mode

    def solve(self, state, target, previous_control):
        try:
            return self._solve(state, target, previous_control)
        except Exception:
            self.reset()
            raise

    def _solve(self, state, target, previous_control):
        arrays = [np.asarray(v, dtype=float) for v in (state, target, previous_control)]
        for value, size in zip(arrays, (self.model.n_states, self.model.n_states, self.model.n_controls)):
            if value.shape != (size,) or not np.isfinite(value).all():
                raise ValueError(f"MPC requires finite state[{self.model.n_states}], "
                                 f"target[{self.model.n_states}], control[{self.model.n_controls}]")
        for i, (name, limits) in enumerate(self.model.state_limits.items()):
            if not limits["min"] <= arrays[0][i] <= limits["max"]:
                raise ValueError(
                    f"measured state outside MPC model envelope: {name}={arrays[0][i]:.9g}, "
                    f"allowed [{limits['min']:.9g}, {limits['max']:.9g}]")
        start = monotonic()
        guess, seed_mode = self._initial_guess(*arrays, start)
        raw = self.problem.solve(*arrays, initial_guess=guess)
        stats = self.problem.solver.stats()
        if not stats.get("success") or stats["return_status"] not in (
            "Solve_Succeeded",
            "Solved_To_Acceptable_Level",
        ):
            raise ValueError("solver: " + str(stats.get("return_status", "unknown")))
        flat = np.asarray(raw["x"]).ravel()
        residual = np.asarray(raw["g"]).ravel()
        lower = np.asarray(
            self.problem.pack_variables_fn(**self.problem.lbx)["flat"]
        ).ravel()
        upper = np.asarray(
            self.problem.pack_variables_fn(**self.problem.ubx)["flat"]
        ).ravel()
        constraint_lower, constraint_upper = self.problem.constraint_bounds()
        if (
            not np.isfinite(flat).all()
            or not np.isfinite(residual).all()
            or np.any(residual < constraint_lower - 1e-4)
            or np.any(residual > constraint_upper + 1e-4)
            or np.any(flat < lower - 1e-6)
            or np.any(flat > upper + 1e-6)
        ):
            raise ValueError("solver returned an invalid or infeasible candidate")
        solution = self.problem.get_solution(raw)
        if self.config.warm_start:
            _, controls = self.problem.unpack_solution(raw)
            self._warm_controls = np.asarray(controls).copy()
            self._warm_target = arrays[1].copy()
            self._warm_started_s = start
        return {
            "initial_guess_mode": seed_mode,
            "solution": solution,
            "solver_status": stats["return_status"],
            "solve_latency_s": monotonic() - start,
            "iterations": int(stats.get("iter_count", 0)),
            "objective_value": float(raw["f"]),
        }
