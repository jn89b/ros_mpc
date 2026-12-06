import unittest
from dataclasses import asdict
import numpy as np
import casadi as ca
from ros_mpc.camera import CameraConfig, CameraEvaluator, TargetExclusionConfig, geometry
from ros_mpc.directional import DirectionalConfig, DirectionalController


class CameraTests(unittest.TestCase):
    def test_boresight_range_and_behind(self):
        evaluator = CameraEvaluator(CameraConfig(azimuth_deg=-90., elevation_deg=-45., minimum_range_m=30., maximum_range_m=250.))
        x = [0., 0., 100., 0., 0., 0., 23.]
        self.assertTrue(evaluator.evaluate(x, [0., -100., 0.])["in_view"])
        self.assertFalse(evaluator.evaluate(x, [0., 100., 200.])["in_view"])
        self.assertFalse(evaluator.evaluate(x, [0., -500., -400.])["in_view"])
        self.assertFalse(evaluator.evaluate(x, [0., -1., 99.])["in_view"])
        self.assertFalse(evaluator.evaluate(x, [200., -100., 0.])["in_view"])

    def test_yaw_and_roll_signs(self):
        evaluator = CameraEvaluator(CameraConfig(azimuth_deg=-90., elevation_deg=-45., minimum_range_m=30., maximum_range_m=250.))
        # Heading north: right/down boresight points east/down.
        x = [0., 0., 100., 0., 0., np.pi/2, 23.]
        self.assertTrue(evaluator.evaluate(x, [100., 0., 0.])["in_view"])
        self.assertFalse(evaluator.evaluate(x, [-100., 0., 0.])["in_view"])
        x[3] = np.pi/4  # left bank rotates the right camera towards the horizon
        self.assertTrue(evaluator.evaluate(x, [100., 0., 100.])["in_view"])

    def test_finite_gradient_at_camera_plane(self):
        x, t = ca.MX.sym('x',7), ca.MX.sym('t',3)
        _, reward, _ = geometry(x,t,CameraConfig())
        f = ca.Function('gradient',[x,t],[ca.gradient(reward,x)])
        for target in ([0.,0.,100.], [0.,100.,100.]):
            self.assertTrue(np.isfinite(f([0,0,100,0,0,0,23],target)).all())
        with self.assertRaises(ValueError):
            CameraConfig(horizontal_fov_deg=180.)

    def test_nose_offset_boresight_and_target_extent(self):
        evaluator = CameraEvaluator(CameraConfig(elevation_deg=0.))
        x = [0.,0.,60.,0.,0.,np.pi/2,23.]
        result = evaluator.evaluate(x,[0.,50.,60.])
        self.assertAlmostEqual(result['range_m'],49.99,places=5)
        self.assertAlmostEqual(result['boresight_error_deg'],0.,places=4)
        self.assertAlmostEqual(result['surface_clearance_m'],45.)
        self.assertTrue(result['full_target_in_view'])
        edge = evaluator.evaluate(x,[0.,99.,60.])
        self.assertTrue(edge['in_view'])
        self.assertFalse(edge['full_target_in_view'])
        self.assertFalse(evaluator.evaluate(x,[0.,-50.,60.])['in_view'])

    def test_target_exclusion_real_solve_and_initial_overlap(self):
        exclusion = TargetExclusionConfig(target_offset_north_m=0., target_offset_up_m=0.)
        controller = DirectionalController(DirectionalConfig(solver_budget_s=1.,
            target_exclusion=asdict(exclusion)))
        result = controller.solve([0,0,60,0,0,np.pi/2,23], [0,100,60,0,0,0,23], [0,0,0,23])
        states = result['solution']['states']
        distance = np.sqrt(states['x']**2+(states['y']-100)**2+(states['z']-60)**2)
        self.assertGreaterEqual(float(distance.min()),11.5-1e-4)
        with self.assertRaises(ValueError):
            controller.solve([0,99,60,0,0,np.pi/2,23], [0,100,60,0,0,0,23], [0,0,0,23])

    def test_pole_lateral_constraint_ignores_vertical_separation(self):
        exclusion = TargetExclusionConfig(geometry="vertical_cylinder",
            target_offset_north_m=0., target_offset_up_m=0.)
        controller = DirectionalController(DirectionalConfig(solver_budget_s=1.,
            target_exclusion=asdict(exclusion)))
        result = controller.solve([30,0,60,0,0,np.pi/2,23],
            [30,100,60,0,0,0,23], [0,0,0,23])
        states = result['solution']['states']
        distance = np.hypot(states['x']-30, states['y']-100)
        self.assertGreaterEqual(float(distance.min()), 11.5-1e-4)
        # A large vertical gap must not make a point inside the pole acceptable.
        with self.assertRaises(ValueError):
            controller.solve([30,99,100,0,0,np.pi/2,23],
                [30,100,60,0,0,0,23], [0,0,0,23])
        evaluator = CameraEvaluator(CameraConfig())
        metrics = evaluator.evaluate([0,0,100,0,0,0,23], [0,0,60],
                                     exclusion_geometry="vertical_cylinder")
        self.assertEqual(metrics['surface_clearance_m'], -5.)
        with self.assertRaises(ValueError):
            TargetExclusionConfig(geometry="unknown")

    def test_real_camera_solve(self):
        controller = DirectionalController(DirectionalConfig(
            solver_budget_s=1.0, camera=asdict(CameraConfig())))
        result = controller.solve([0,0,100,0,0,np.pi/2,23],
                                  [0,200,100,0,0,0,23], [0,0,0,23])
        self.assertIn(result['solver_status'], ('Solve_Succeeded','Solved_To_Acceptable_Level'))


if __name__ == '__main__':
    unittest.main()
