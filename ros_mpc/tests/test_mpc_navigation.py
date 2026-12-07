"""Offline navigation command model and real optimizer regression checks."""
import unittest
from dataclasses import replace
from math import pi

import casadi as ca
import numpy as np

from ros_mpc.navigation import NavigationConfig, NavigationController, NavigationModel, attitude_state
from ros_mpc.worker import _controller_factory


class NavigationTests(unittest.TestCase):
    def test_cruise_cost_replaces_speed_trim_and_tracks_route_reference(self):
        for weight in (0., 1., 2.):
            config = NavigationConfig(horizon=2, navigation_cruise_speed_weight=weight,
                objective_weights=dict(waypoint_weight=0., control_weight=.01, slew_weight=0.))
            controller = NavigationController(config)
            p = controller.problem
            cost = ca.Function('cruise_cost', [p.X, p.U, p.P], [p.compute_total_cost()])
            for reference in (21., 23., 29.):
                state = np.array([0., 0., 60., 0., 0., 0., reference])
                for offset in (-1., 0., 1.):
                    command = np.array([0., 60., reference+offset])
                    actual = float(cost(np.tile(state[:,None], (1,3)),
                        np.tile(command[:,None], (1,2)), np.r_[state,state,command]))
                    expected = (weight if weight else .01/100)*offset**2
                    self.assertAlmostEqual(actual, expected)

    def test_cruise_weight_rejects_invalid_settings(self):
        for value in (-1., float('inf'), float('nan'), True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                NavigationConfig(navigation_cruise_speed_weight=value)

    def test_coarse_bank_horizon_recorded_initial_state(self):
        # Recorded pilot startup; generous offline budget verifies formulation,
        # while the separate benchmark records actual runtime failures/timings.
        config = NavigationConfig(bank_lag=True, dt_s=.2, solver_budget_s=1.,
            objective_mode='range_boresight',
            camera=dict(maximum_range_m=10., target_offset_east_m=8.5, target_offset_north_m=-275., target_offset_up_m=0.),
            target_exclusion=dict(geometry='finite_cylinder', target_radius_m=1., target_height_m=60.,
                aircraft_radius_m=3., clearance_margin_m=3., target_offset_east_m=8.5,
                target_offset_north_m=-275., target_offset_up_m=0.))
        controller = NavigationController(config)
        result = controller.solve([17.423679,1756.635986,63.4,.0078055,.0119617,1.5603163,22.6392,-.00904375],
            [17.422354,2155.730171,60.009626,0,0,1.57079965,23,0], [1.5603163,63.4,22.6392])
        self.assertEqual(result['solver_status'], 'Solve_Succeeded')
        self.assertEqual(config.horizon*config.dt_s, 3.)
        self.assertEqual(len(result['solution']['states']['bank']), 16)
    def test_bank_mode_climb_transient_preserves_pitch_envelope(self):
        model = NavigationModel(NavigationConfig(bank_lag=True))
        self.assertEqual(model.climb_command_limit, 3.)
        self.assertAlmostEqual(model.climb_limit, 20*np.sin(pi/12))
        state = [0, 0, 63.096, .285, -3.2334513664, 1.44, 22.052, -.067]
        derivative = np.asarray(model.function(state, [1.44, 50, 23])).ravel()
        self.assertGreater(derivative[4], 0.)  # Returns toward the bounded demand.
        self.assertLess(abs(float(attitude_state(ca.DM(state), True)[4])), pi/12)
        controller = NavigationController(NavigationConfig(bank_lag=True, horizon=5, solver_budget_s=.5))
        result = controller.solve(state, [0, 100, 60, 0, 0, 1.44, 23, 0], [1.44, 60, 23])
        self.assertEqual(result['solver_status'], 'Solve_Succeeded')
        state[4] = -model.climb_limit-.01
        with self.assertRaisesRegex(ValueError, 'model envelope'):
            controller.solve(state, [0, 100, 60, 0, 0, 1.44, 23, 0], [1.44, 60, 23])
    def test_bank_lag_speed_scaling_and_heading_offset(self):
        config = NavigationConfig(bank_lag=True)
        model = NavigationModel(config)
        slow = np.array([0, 0, 65, -.3, 0, 1.4, 22, .1])
        fast = slow.copy()
        fast[6] = 30.
        a = np.asarray(model.function(slow, [.5, 65, 22])).ravel()
        b = np.asarray(model.function(fast, [.5, 65, 30])).ravel()
        self.assertAlmostEqual(a[5]*22, b[5]*30)
        self.assertLess(a[5], -4/30)
        self.assertEqual(a[7], 0.)
        pose = np.asarray(attitude_state(ca.DM(slow), True)).ravel()
        self.assertAlmostEqual(pose[3], -.3)
        self.assertAlmostEqual(pose[5], 1.5)
        self.assertLessEqual(model.bank_command_limit, np.arctan(4/9.81))

    def test_bank_lag_recorded_crossing_solves_and_preserves_warm_start(self):
        controller = NavigationController(NavigationConfig(bank_lag=True, horizon=5, solver_budget_s=.5))
        state = [0, 0, 65, -.30006071925, .066, 1.45, 21.91908, .02]
        target = [0, 100, 65, 0, 0, pi/2, 23, 0]
        first = controller.solve(state, target, [1.45, 65, 23])
        self.assertEqual(first['solver_status'], 'Solve_Succeeded')
        self.assertIn('bank', first['solution']['states'])
        state[-1] = .03
        second = controller.solve(state, target, [1.45, 65, 23])
        self.assertEqual(second['initial_guess_mode'], 'shifted')
        bad = state.copy()
        bad[3] = pi/4+.001
        with self.assertRaisesRegex(ValueError, 'model envelope'):
            controller.solve(bad, target, [1.45, 65, 23])
        self.assertIsNone(controller._warm_controls)

    def test_bank_lag_finite_pole_uses_eight_state_parameter_offset(self):
        config = NavigationConfig(bank_lag=True, horizon=5, solver_budget_s=.5,
            target_exclusion=dict(geometry='finite_cylinder', target_radius_m=1.,
                target_height_m=60., aircraft_radius_m=3., clearance_margin_m=3.,
                target_offset_east_m=0., target_offset_north_m=0., target_offset_up_m=0.))
        controller = NavigationController(config)
        # Initial position lies within the pole. The target starts at P[8], not P[7].
        with self.assertRaises(ValueError):
            controller.solve([50, 60, 60, 0, 0, 0, 23, .2],
                             [50, 60, 60, 0, 0, 0, 23, 0], [0, 60, 23])

    def setUp(self):
        self.config = NavigationConfig(horizon=5, solver_budget_s=.2)
        self.state = np.array([0., 0., 70., 0., 0., 0., 25.])
        self.target = np.array([50., 0., 70., 0., 0., 0., 25.])
        self.control = np.array([0., 70., 25.])

    def test_finite_lag_and_limits(self):
        model = NavigationModel(self.config)
        next_state = model.rk45(self.state, np.array([1., 140., 30.]), .1)
        self.assertGreater(next_state[3], 0)
        self.assertLess(next_state[3], model.turn_limit)
        self.assertGreater(next_state[4], 0)
        self.assertLess(next_state[4], model.climb_limit)
        self.assertLessEqual(next_state[6]-25, .2+1e-9)
        self.assertLess(next_state[5], .025)
        # Estimated attitude is bounded by the conservative rate envelope.
        envelope = self.state.copy()
        envelope[3:5] = [model.turn_limit, model.climb_limit]
        envelope[6] = self.config.maximum_speed_mps
        attitude = np.asarray(attitude_state(ca.DM(envelope))).ravel()
        self.assertLessEqual(abs(attitude[3]), self.config.max_roll_rad+1e-12)
        self.assertLessEqual(abs(attitude[4]), self.config.max_pitch_rad+1e-12)

    def test_angle_wrap_short_turn(self):
        model = NavigationModel(self.config)
        state = self.state.copy()
        state[5] = pi-.01
        result = model.rk45(state, np.array([-pi+.01, 70, 25]), .1)
        self.assertGreater(result[3], 0)
        self.assertLess(result[3], .01)
        # Integrated direction remains continuous instead of jumping at pi.
        state[5] = pi+.01
        result = model.rk45(state, np.array([-pi+.02, 70, 25]), .1)
        self.assertGreater(result[5], pi)

    def test_invalid_settings(self):
        for field, value in (("direction_time_constant_s", 0),
                             ("climb_time_constant_s", .001),
                             ("maximum_acceleration_mps2", float("nan")),
                             ("maximum_turn_rate_rad_s", -1),
                             ("maximum_climb_rate_mps", 30),
                             ("objective_mode", "legacy")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                replace(self.config, **{field: value})

    def test_real_solve_warm_start_reset_and_envelope(self):
        controller = NavigationController(self.config)
        first = controller.solve(self.state, self.target, self.control)
        self.assertEqual(first["initial_guess_mode"], "rollout")
        second = controller.solve(self.state, self.target, self.control)
        self.assertEqual(second["initial_guess_mode"], "shifted")
        self.assertEqual(controller._warm_controls.shape, (3, self.config.horizon))
        changed_target = self.target.copy()
        changed_target[0] += 1
        changed = controller.solve(self.state, changed_target, self.control)
        self.assertEqual(changed["initial_guess_mode"], "rollout")
        self.assertEqual(set(second["solution"]["controls"]),
                         {"direction_cmd", "altitude_cmd", "airspeed_cmd"})
        controller.reset()
        self.assertIsNone(controller._warm_controls)
        bad = self.state.copy()
        bad[3] = 1
        with self.assertRaisesRegex(ValueError, "outside MPC model envelope"):
            controller.solve(bad, self.target, self.control)
        self.assertIsNone(controller._warm_controls)
        bad = self.state.copy()
        bad[4] = 10
        with self.assertRaisesRegex(ValueError, "outside MPC model envelope"):
            controller.solve(bad, self.target, self.control)

    def test_factory_and_payload_finite_pole(self):
        controller = _controller_factory({"controller_kind": "navigation", "horizon": 5,
            "solver_budget_s": .5, "objective_mode": "range_boresight",
            "objective_weights": {"range_weight": .01, "boresight_weight": .01, "range_violation_weight": .01},
            "camera": {"minimum_range_m": 0, "maximum_range_m": 10,
                       "target_offset_north_m": 0, "target_offset_up_m": 0},
            "target_exclusion": {"geometry": "finite_cylinder", "target_radius_m": 1,
                                 "target_height_m": 60, "aircraft_radius_m": 3,
                                 "clearance_margin_m": 3}})
        result = controller.solve(self.state, self.target, self.control)
        self.assertTrue(np.isfinite(result["objective_value"]))
        self.assertEqual(result["solver_status"], "Solve_Succeeded")
        with self.assertRaises(ValueError):
            _controller_factory({"controller_kind": "unknown"})

    def test_real_wrap_seam_solve(self):
        controller = NavigationController(self.config)
        state = self.state.copy()
        state[5] = pi-.01
        target = self.target.copy()
        target[0] = -50
        target[5] = -pi+.01
        result = controller.solve(state, target, [-pi+.01, 70, 25])
        self.assertEqual(result["solver_status"], "Solve_Succeeded")
        self.assertTrue(np.isfinite(result["objective_value"]))
        commands = result["solution"]["controls"]["direction_cmd"]
        self.assertTrue(np.all(np.abs(commands) <= pi+1e-6))

    def test_first_slew_uses_previous_navigation_command(self):
        controller = NavigationController(self.config)
        problem = controller.problem
        evaluate = ca.Function("navigation_cost", [problem.X, problem.U, problem.P],
                               [problem.compute_total_cost()])
        states = np.repeat(self.state[:, None], self.config.horizon+1, axis=1)
        controls = np.repeat(self.control[:, None], self.config.horizon, axis=1)
        parameters = np.concatenate([self.state, self.target, self.control])
        baseline = float(evaluate(states, controls, parameters))
        parameters[14] = 1
        self.assertGreater(float(evaluate(states, controls, parameters)), baseline)

    def test_exact_study_fixture_default_payload_weights(self):
        from ros_mpc.camera import finite_cylinder_distance_squared
        offsets = {"target_offset_east_m": 8.5, "target_offset_north_m": -275,
                   "target_offset_up_m": 0}
        config = NavigationConfig(
            solver_budget_s=1, objective_mode="range_boresight",
            camera={**offsets, "minimum_range_m": 0, "maximum_range_m": 10},
            target_exclusion={**offsets, "geometry": "finite_cylinder",
                              "target_radius_m": 1, "target_height_m": 60,
                              "aircraft_radius_m": 3, "clearance_margin_m": 3})
        controller = NavigationController(config)
        result = controller.solve([0, 0, 60, 0, 0, pi/2, 23],
                                  [0, 400, 60, 0, 0, pi/2, 23], [pi/2, 60, 23])
        self.assertEqual(result["solver_status"], "Solve_Succeeded")
        states = result["solution"]["states"]
        padding = config.maximum_speed_mps*config.dt_s/2
        for point in zip(states["x"], states["y"], states["z"]):
            distance_squared = float(finite_cylinder_distance_squared(
                ca.DM(point), ca.DM([8.5, 125, 60]), 1, 60))
            self.assertGreaterEqual(distance_squared, (6+padding)**2-1e-4)

    def test_real_spawned_worker_navigation_dispatch_and_trace(self):
        import json
        import tempfile
        from pathlib import Path
        from time import monotonic, sleep
        from ros_mpc.worker import SolverWorker, WorkerSettings
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory)/"navigation.jsonl"
            worker = SolverWorker(
                {"controller_kind": "navigation", "horizon": 5, "solver_budget_s": .08},
                WorkerSettings(deadline_s=.1, trace_path=str(trace)))
            try:
                deadline = monotonic()+5
                while not worker.ready and monotonic() < deadline:
                    worker.poll()
                    sleep(.001)
                self.assertTrue(worker.ready, worker.last_error)
                self.assertTrue(worker.submit(self.state, self.target, self.control, ("route", 0)))
                while worker.busy and monotonic() < deadline:
                    worker.poll()
                    sleep(.001)
                self.assertIsNotNone(worker.last_result, worker.last_error)
                worker.reset()
                self.assertIsNone(worker.last_result)
            finally:
                worker.close()
            records = [json.loads(line) for line in trace.read_text().splitlines()]
            self.assertEqual(records[0]["config"]["controller_kind"], "navigation")
            self.assertEqual(len(records[1]["request"]["control"]), 3)
            self.assertIsNone(records[1]["error"])
