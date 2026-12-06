import unittest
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
