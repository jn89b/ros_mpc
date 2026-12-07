"""Offline navigation command model and real optimizer regression checks."""
import unittest
from dataclasses import replace
from math import pi

import casadi as ca
import numpy as np

from ros_mpc.navigation import NavigationConfig, NavigationController, NavigationModel, attitude_state
from ros_mpc.worker import _controller_factory


class NavigationTests(unittest.TestCase):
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
