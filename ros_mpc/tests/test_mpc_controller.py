import unittest
from unittest.mock import patch
import numpy as np
import casadi as ca
from optitraj.mpc.optimization import OptimalControlProblem
from optitraj.utils.data_container import MPCParams
from ros_mpc.directional import (
    DirectionalConfig,
    DirectionalController,
    DirectionalProblem,
    build_model,
    select_reference,
)
from ros_mpc.PlaneOptControl import PlaneOptControl


class ControllerTests(unittest.TestCase):
    def test_state_margin_accepts_measured_overshoot_without_widening_controls(self):
        margin = np.deg2rad(5.)
        config = DirectionalConfig(roll_state_margin_rad=margin,
                                   pitch_state_margin_rad=margin, solver_budget_s=1.)
        controller = DirectionalController(config)
        legacy = build_model(DirectionalConfig())
        self.assertEqual(controller.model.control_limits, legacy.control_limits)
        self.assertAlmostEqual(controller.model.state_limits['phi']['max'], np.deg2rad(50.))
        self.assertAlmostEqual(controller.model.state_limits['theta']['max'], np.deg2rad(20.))
        # Reproduce the measured attitude peaks; altitude is isolated here.
        state = [0., 0., 100., .84629917, .30965468, 0., 23.]
        target = [50., 0., 100., 0., 0., 0., 23.]
        controls = [state[3], -state[4], 0., 23.]
        with self.assertRaisesRegex(ValueError, 'envelope: phi='):
            DirectionalController(DirectionalConfig()).solve(state, target, controls)
        result = controller.solve(state, target, controls)
        self.assertIn(result['solver_status'], ('Solve_Succeeded', 'Solved_To_Acceptable_Level'))
        for name, limits in controller.model.control_limits.items():
            values = np.asarray(result['solution']['controls'][name])
            self.assertTrue(np.all(values >= limits['min']-1e-6))
            self.assertTrue(np.all(values <= limits['max']+1e-6))
        for index, value, name in ((3, np.deg2rad(50.01), 'phi'),
                                   (4, -np.deg2rad(20.01), 'theta'), (2, 49., 'z'),
                                   (6, 18.625822, 'v')):
            bad = state.copy()
            bad[index] = value
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'envelope: '+name+'='):
                controller.solve(bad, target, controls)

    def test_state_margins_reject_invalid_values(self):
        for name in ('roll_state_margin_rad', 'pitch_state_margin_rad'):
            for value in (-.01, float('nan'), float('inf'), np.pi/2):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    DirectionalConfig(**{name: value})

    def test_time_constants_preserve_default_model_derivatives(self):
        from ros_mpc.models.MathModel import PlaneKinematicModel
        config = DirectionalConfig()
        model = build_model(config)
        legacy = PlaneKinematicModel()
        self.assertEqual((model.tau_phi, model.tau_theta, model.tau_v), (.2, .1, .15))
        state = np.array([10., 20., 100., .1, -.03, .7, 23.])
        control = np.array([.2, .04, .1, 25.])
        actual = np.asarray(model.function(state, control)).ravel()
        np.testing.assert_array_equal(actual, np.asarray(legacy.function(state, control)).ravel())
        self.assertAlmostEqual(actual[3], (.2-.1)/.2)
        self.assertAlmostEqual(actual[4], (-.04+.03)/.1)
        self.assertAlmostEqual(actual[6], (25.-23.)/.15)

    def test_custom_time_constants_reach_real_model_and_rk4(self):
        config = DirectionalConfig(roll_time_constant_s=.8, pitch_time_constant_s=.4,
                                   speed_time_constant_s=.6)
        model = build_model(config)
        state = np.array([0., 0., 100., .1, -.03, .7, 23.])
        control = np.array([.2, .04, .1, 25.])
        actual = np.asarray(model.function(state, control)).ravel()
        self.assertEqual(model.dt_val, config.dt_s)
        self.assertAlmostEqual(actual[3], (.2-.1)/.8)
        self.assertAlmostEqual(actual[4], (-.04+.03)/.4)
        self.assertAlmostEqual(actual[6], (25.-23.)/.6)
        problem = DirectionalProblem(MPCParams(Q=np.eye(7), R=np.eye(4), N=2, dt=.1), model)
        controls = np.repeat(control[:, None], 2, axis=1)
        states, _ = problem.rollout_initial_guess(state, controls)
        for index, command, tau in ((3, control[0], .8), (4, -control[1], .4), (6, control[3], .6)):
            a = -config.dt_s/tau
            amplification = 1+a+a*a/2+a**3/6+a**4/24
            self.assertAlmostEqual(states[index, 1], command+(state[index]-command)*amplification)

    def test_time_constants_reject_invalid_or_unstable_lags(self):
        names = ("roll_time_constant_s", "pitch_time_constant_s", "speed_time_constant_s")
        for name in names:
            for value in (0., -1., float('nan'), float('inf'), True, "0.2", .1/2.785, .01):
                with self.subTest(name=name, value=value), self.assertRaisesRegex(ValueError, name):
                    DirectionalConfig(**{name: value})
            DirectionalConfig(**{name: .1/2.785+1e-6})
            with self.assertRaisesRegex(ValueError, 'stable RK4'):
                DirectionalConfig(dt_s=.6, **{name: .2})

    def test_time_shifted_seed_uses_new_state_and_preserves_dynamics(self):
        controller = DirectionalController(DirectionalConfig(solver_budget_s=1.))
        state = np.array([0., 0., 100., 0., 0., 0., 22.])
        target = state.copy()
        control = np.array([0., 0., 0., 22.])
        cached = np.repeat(control[:, None], 15, axis=1)
        cached[0] = np.linspace(0., .2, 15)
        controller._warm_controls = cached.copy()
        controller._warm_target = target.copy()
        controller._warm_started_s = 10.
        guess, mode = controller._initial_guess(state, target, control, 10.15)
        self.assertEqual(mode, "shifted")
        np.testing.assert_array_equal(guess[1][:, :-1], cached[:, 1:])
        np.testing.assert_array_equal(guess[1][:, -1], cached[:, -1])
        np.testing.assert_array_equal(guess[0][:, 0], state)
        f = ca.Function("seed_constraints", [controller.problem.X, controller.problem.U,
                        controller.problem.P], [controller.problem.g])
        residual = np.asarray(f(*guess, np.r_[state, target])).ravel()
        np.testing.assert_allclose(residual, 0., atol=1e-12)
        # A 30-Hz request does not discard a whole 100-ms control knot.
        guess, _ = controller._initial_guess(state, target, control, 10.03)
        np.testing.assert_array_equal(guess[1], cached)
        _, mode = controller._initial_guess(state, target, control, 12.)
        self.assertEqual(mode, "rollout")

    def test_seed_reset_on_target_change_bad_input_and_solver_failure(self):
        controller = DirectionalController(DirectionalConfig(solver_budget_s=1.))
        state = np.array([0., 0., 100., 0., 0., 0., 22.])
        target = state.copy(); target[0] = 100.
        control = np.array([0., 0., 0., 22.])
        first = controller.solve(state, target, control)
        self.assertEqual(first["initial_guess_mode"], "rollout")
        second = controller.solve(state, target, control)
        self.assertEqual(second["initial_guess_mode"], "shifted")
        changed = target.copy(); changed[0] += 1.
        _, mode = controller._initial_guess(state, changed, control, controller._warm_started_s+.01)
        self.assertEqual(mode, "rollout")
        self.assertIsNone(controller._warm_controls)
        controller.solve(state, target, control)
        with self.assertRaises(ValueError):
            controller.solve([float("nan")]*7, target, control)
        self.assertIsNone(controller._warm_controls)
        controller.solve(state, target, control)
        with patch.object(controller.problem, "solve", side_effect=RuntimeError("injected")):
            with self.assertRaises(RuntimeError):
                controller.solve(state, target, control)
        self.assertIsNone(controller._warm_controls)
        controller.reset()
        self.assertIsNone(controller._warm_started_s)

    def test_nonfinite_solver_result_clears_seed(self):
        controller = DirectionalController(DirectionalConfig(solver_budget_s=1.))
        state = np.array([0., 0., 100., 0., 0., 0., 22.])
        target = state.copy(); target[0] = 100.
        control = np.array([0., 0., 0., 22.])
        controller.solve(state, target, control)
        real_solve = controller.problem.solve
        def nonfinite(*args, **kwargs):
            raw = real_solve(*args, **kwargs)
            raw['x'][0] = float('nan')
            return raw
        with patch.object(controller.problem, 'solve', side_effect=nonfinite):
            with self.assertRaisesRegex(ValueError, 'invalid or infeasible'):
                controller.solve(state, target, control)
        self.assertIsNone(controller._warm_controls)

    def test_disabled_seed_and_control_bounds(self):
        controller = DirectionalController(DirectionalConfig(warm_start=False))
        self.assertEqual(controller._initial_guess(None, None, None, 0.), (None, "disabled"))
        controller = DirectionalController(DirectionalConfig())
        state = np.array([0., 0., 100., 0., 0., 0., 22.])
        guess, mode = controller._initial_guess(state, state, np.array([10., -10., 10., 100.]), 0.)
        self.assertEqual(mode, "rollout")
        for i, limits in enumerate(controller.model.control_limits.values()):
            self.assertTrue(np.all(guess[1][i] >= limits["min"]))
            self.assertTrue(np.all(guess[1][i] <= limits["max"]))
        with self.assertRaises(ValueError):
            DirectionalConfig(warm_start="yes")

    def test_objective_and_constraints_match_legacy(self):
        model = build_model(DirectionalConfig())
        params = MPCParams(
            Q=np.diag([1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]),
            R=np.diag([0.25, 0.25, 0.25, 1.0]),
            N=15,
            dt=0.1,
        )
        old, new = PlaneOptControl(params, model), DirectionalProblem(params, model)
        self.assertIsInstance(new, OptimalControlProblem)
        rng = np.random.default_rng(8)
        arguments = (
            rng.normal(size=(7, 16)),
            rng.normal(size=(4, 15)),
            rng.normal(size=14),
        )
        outputs = []
        for problem in (old, new):
            f = ca.Function(
                "comparison",
                [problem.X, problem.U, problem.P],
                [problem.compute_total_cost(), problem.g],
            )
            outputs.append(f(*arguments))
        for before, after in zip(*outputs):
            np.testing.assert_allclose(before, after, rtol=0, atol=0)

    def test_model_signs_and_axes(self):
        model = build_model(DirectionalConfig())
        x = np.array([0.0, 0.0, 100.0, 0.1, 0.1, 0.0, 22.0])
        derivative = np.array(model.function(x, [0.0, -0.1, 0.0, 22.0])).ravel()
        self.assertGreater(derivative[0], 0)
        self.assertAlmostEqual(derivative[1], 0)
        self.assertGreater(derivative[2], 0)  # positive model theta climbs
        self.assertGreater(derivative[5], 0)  # positive model phi turns left
        x[5] = np.pi / 2
        derivative = np.array(model.function(x, [0.0, 0.0, 0.0, 22.0])).ravel()
        self.assertAlmostEqual(derivative[0], 0)
        self.assertGreater(derivative[1], 0)

    def test_selection_does_not_use_initial_state_or_extrapolate(self):
        solution = {
            "states": {k: [0.0, 1.0, 2.0] for k in ("phi", "theta", "psi", "v")}
        }
        self.assertEqual(select_reference(solution, 0.0, 0.1), (1.0,) * 4)
        self.assertEqual(select_reference(solution, 0.11, 0.1), (2.0,) * 4)
        with self.assertRaises(IndexError):
            select_reference(solution, 1.0, 0.1)
        with self.assertRaises(ValueError):
            select_reference(solution, float("nan"), 0.1)

    def test_configuration_rejects_invalid_bounds(self):
        for settings in (
            {"dt_s": 0},
            {"maximum_speed_mps": 19},
            {"horizon": 0},
            {"max_roll_rad": 2.0},
            {"solver_budget_s": float("nan")},
        ):
            with self.assertRaises(ValueError):
                DirectionalConfig(**settings)

    def test_real_solve_and_bad_input(self):
        controller = DirectionalController(DirectionalConfig(solver_budget_s=1.0))
        state = [0.0, 0.0, 100.0, 0.0, 0.0, 0.0, 22.0]
        result = controller.solve(
            state, [100.0, 0.0, 100.0, 0.0, 0.0, 0.0, 22.0], [0.0, 0.0, 0.0, 22.0]
        )
        self.assertIn(
            result["solver_status"], ("Solve_Succeeded", "Solved_To_Acceptable_Level")
        )
        reference = select_reference(result["solution"], 0.02, 0.1)
        self.assertTrue(np.isfinite(reference).all())
        self.assertGreaterEqual(reference[3], 20.0 - 1e-6)
        with self.assertRaisesRegex(ValueError, "envelope"):
            controller.solve(
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 22.0], state, [0.0, 0.0, 0.0, 22.0]
            )
        with self.assertRaisesRegex(ValueError, "finite"):
            controller.solve([float("nan")] * 7, state, [0.0] * 4)
