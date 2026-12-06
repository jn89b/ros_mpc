import unittest
from dataclasses import asdict

import casadi as ca
import numpy as np

from ros_mpc.camera import CameraConfig, TargetExclusionConfig
from ros_mpc.directional import DirectionalConfig, DirectionalController
from ros_mpc.payload_objective import PayloadCostConfig, objective_components, payload_terms


class PayloadObjectiveTests(unittest.TestCase):
    def setUp(self):
        self.camera = CameraConfig(elevation_deg=0., target_offset_north_m=0., target_offset_up_m=0.)

    def test_range_and_boresight_ordering_including_behind(self):
        state = ca.DM([0, 0, 60, 0, 0, 0, 23])
        def terms(target):
            return [float(v) for v in payload_terms(state, ca.DM(target), self.camera)]
        near, far = terms([30.01, 0, 60]), terms([80.01, 0, 60])
        self.assertLess(near[0], far[0])
        self.assertAlmostEqual(near[0], .09)
        self.assertAlmostEqual(near[1], 0.)
        side, behind = terms([.01, 30, 60]), terms([-29.99, 0, 60])
        self.assertAlmostEqual(side[1], 1.)
        self.assertAlmostEqual(behind[1], 2.)
        self.assertGreater(terms([150, 0, 60])[2], 0.)
        self.assertEqual(terms([1, 0, 60])[2], 0.)
        archived = CameraConfig(**(asdict(self.camera) | {'minimum_range_m': 5.}))
        archived_penalty = payload_terms(state, ca.DM([1, 0, 60]), archived)[2]
        self.assertGreater(float(archived_penalty), 0.)
        # Coincidence remains finite with no minimum-range violation in 0..R.
        self.assertEqual(terms([.01, 0, 60])[2], 0.)

    def test_gradients_finite_and_active_outside_fov(self):
        x, target = ca.MX.sym('x', 7), ca.MX.sym('target', 3)
        terms = ca.vertcat(*payload_terms(x, target, self.camera))
        f = ca.Function('terms', [x, target], [terms, ca.jacobian(terms, x)])
        for t in ([.01, 0, 60], [0, 100, 60], [-100, 0, 60], [150, 20, 60]):
            values, gradient = f([0, 0, 60, 0, 0, 0, 23], t)
            self.assertTrue(np.isfinite(values).all())
            self.assertTrue(np.isfinite(gradient).all())
        _, gradient = f([0, 0, 60, 0, 0, 0, 23], [0, 100, 60])
        self.assertLess(float(gradient[1, 5]), -.9)  # turning left improves alignment

    def test_additive_cost_has_equal_stage_weights_and_trim_speed(self):
        config = DirectionalConfig(horizon=2, objective_mode='tracking')
        x = np.zeros((7, 3)); x[2] = 60.; x[6] = 23.
        u = np.zeros((4, 2)); u[3] = 23.
        p = ca.DM([0, 0, 60, 0, 0, 0, 23, 0, 0, 60, 0, 0, 0, 23])
        terms = objective_components(ca.DM(x), ca.DM(u), p, config)
        self.assertAlmostEqual(float(sum(terms.values())), 0.)
        values = []
        for k in (1, 2):
            moved = x.copy(); moved[0, k] = 100.
            values.append(float(sum(objective_components(ca.DM(moved), ca.DM(u), p, config).values())))
        self.assertAlmostEqual(values[0], .025)
        self.assertAlmostEqual(values[0], values[1])
        u[3] = 20.
        terms = objective_components(ca.DM(x), ca.DM(u), p, config)
        self.assertGreater(float(terms['control']), 0.)
        self.assertGreater(float(terms['slew']), 0.)

    def test_invalid_modes_geometry_and_weights(self):
        for options in ({'objective_mode': 'unknown'}, {'objective_mode': 'range_boresight'},
                        {'objective_weights': {'range_weight': -1.}},
                        {'objective_weights': {'boresight_weight': float('nan')}},
                        {'objective_mode': 'range_boresight', 'camera': asdict(self.camera),
                         'objective_weights': {'range_weight': 0., 'boresight_weight': 0.}}):
            with self.assertRaises(ValueError):
                DirectionalConfig(**options)

    def test_real_payload_solve_keeps_finite_pole_clearance(self):
        exclusion = TargetExclusionConfig(geometry='finite_cylinder', target_radius_m=1.,
            target_offset_north_m=0., target_offset_up_m=0.)
        config = DirectionalConfig(objective_mode='range_boresight', camera=asdict(self.camera),
            target_exclusion=asdict(exclusion), solver_budget_s=2.)
        controller = DirectionalController(config)
        result = controller.solve([0, 0, 60, 0, 0, 0, 23],
                                  [100, 10.5, 60, 0, 0, 0, 23], [0, 0, 0, 23])
        states = result['solution']['states']
        horizontal = np.hypot(states['x'] - 100, states['y'] - 10.5)
        side = np.maximum(horizontal - 1, 0)
        cap = np.maximum(np.maximum(states['z'] - 60, -states['z']), 0)
        self.assertGreaterEqual(float(np.hypot(side, cap).min()), 9.5 - 1e-4)
        with self.assertRaisesRegex(ValueError, 'solver'):
            controller.solve([99, 10.5, 60, 0, 0, 0, 23],
                             [100, 10.5, 60, 0, 0, 0, 23], [0, 0, 0, 23])


if __name__ == '__main__':
    unittest.main()
