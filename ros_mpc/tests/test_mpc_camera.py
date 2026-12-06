import unittest
from dataclasses import asdict
import numpy as np
import casadi as ca
from ros_mpc.camera import CameraConfig, CameraEvaluator, TargetExclusionConfig, geometry, finite_cylinder_distance_squared
from ros_mpc.directional import DirectionalConfig, DirectionalController


class CameraTests(unittest.TestCase):
    def test_maximum_range_settings_cover_zero_through_maximum(self):
        state = [0., 0., 0., 0., 0., 0., 23.]
        self.assertEqual(CameraConfig().minimum_range_m, 0.)
        for maximum in (5., 15., 100.):
            with self.subTest(maximum=maximum):
                evaluator = CameraEvaluator(CameraConfig(elevation_deg=0., offset_forward_m=0.,
                                                         maximum_range_m=maximum))
                for distance in (0., 1., maximum/2, maximum):
                    result = evaluator.evaluate(state, [distance, 0., 0.])
                    self.assertTrue(result['in_range'])
                    self.assertEqual(result['range_m'], distance)
                    if distance > 0:
                        self.assertTrue(result['in_view'])
                    if distance == maximum:
                        self.assertEqual(result['frustum_margin_6_m'], 0.)
                outside = evaluator.evaluate(state, [np.nextafter(maximum, np.inf), 0., 0.])
                self.assertFalse(outside['in_range'])
                self.assertFalse(outside['in_view'])

    def test_explicit_archived_minimum_range_is_preserved(self):
        evaluator = CameraEvaluator(CameraConfig(elevation_deg=0., offset_forward_m=0.,
                                                 minimum_range_m=5., maximum_range_m=15.))
        state = [0., 0., 0., 0., 0., 0., 23.]
        self.assertFalse(evaluator.evaluate(state, [4.99, 0., 0.])['in_range'])
        exact = evaluator.evaluate(state, [5., 0., 0.])
        self.assertTrue(exact['in_range'])
        self.assertTrue(exact['in_view'])
        self.assertEqual(exact['frustum_margin_5_m'], 0.)

    def test_physical_range_includes_rotated_nose_translation(self):
        evaluator = CameraEvaluator(CameraConfig(elevation_deg=0., offset_forward_m=.5,
                                                 maximum_range_m=5.))
        state = [10., 20., 30., .3, .2, .7, 23.]
        nose = np.array([np.cos(.2)*np.cos(.7), np.cos(.2)*np.sin(.7), np.sin(.2)])
        target = np.array(state[:3])+5.5*nose
        result = evaluator.evaluate(state, target)
        self.assertAlmostEqual(result['range_m'], 5., places=12)
        # Geometry's differentiable distance/reward is still regularized.
        _, _, smooth_distance = evaluator.function(state, target)
        self.assertGreater(float(smooth_distance), result['range_m'])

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

    def test_finite_pole_side_cap_corner_and_base(self):
        evaluator = CameraEvaluator(CameraConfig())
        for position, expected in (([10,0,30],6.), ([0,0,69],6.),
                                   ([4,0,64],2.), ([0,0,-9],6.), ([0,0,30],-3.)):
            value = evaluator.evaluate([*position,0,0,0,23], [0,0,60],
                target_radius_m=1., exclusion_geometry='finite_cylinder', target_height_m=60.)
            self.assertAlmostEqual(value['surface_clearance_m'], expected)
        legacy = TargetExclusionConfig('sphere', 1., 3., 5., 0., 0., 0.)
        self.assertEqual(legacy.target_radius_m,1.)
        self.assertEqual(legacy.target_height_m,60.)
        for height in (0., -1., float('nan')):
            with self.assertRaises(ValueError):
                TargetExclusionConfig(geometry='finite_cylinder', target_height_m=height)
        x = ca.MX.sym('position',3)
        squared = finite_cylinder_distance_squared(x, ca.DM([0,0,60]), 1.,60.)
        f = ca.Function('pole_gradient',[x],[squared,ca.gradient(squared,x)])
        for position in ([0,0,69.5],[1,0,60],[0,0,0],[10.5,0,30]):
            distance,gradient=f(position)
            self.assertTrue(np.isfinite(gradient).all())
            exact=max(np.hypot(position[0],position[1])-1,0)**2 + max(position[2]-60,-position[2],0)**2
            self.assertLessEqual(float(distance), exact+1e-9)
            self.assertAlmostEqual(float(distance),exact,places=4)

    def test_finite_pole_real_overflight_solve_and_low_cap_rejection(self):
        exclusion = TargetExclusionConfig(geometry='finite_cylinder', target_radius_m=1.,
            target_height_m=60., target_offset_north_m=-100., target_offset_up_m=-9.5)
        controller = DirectionalController(DirectionalConfig(solver_budget_s=1.,
            target_exclusion=asdict(exclusion)))
        result = controller.solve([0,85,69.5,0,0,np.pi/2,23],
                                  [0,200,69.5,0,0,0,23],[0,0,0,23])
        states=result['solution']['states']
        gaps=np.hypot(np.maximum(np.hypot(states['x'],states['y']-100)-1,0),
                      np.maximum(np.maximum(states['z']-60,-states['z']),0))
        self.assertGreaterEqual(float(gaps.min()),9.5-1e-4)
        self.assertGreater(float(states['y'].max()),100.)
        with self.assertRaises(ValueError):
            controller.solve([0,100,68,0,0,np.pi/2,23],
                             [0,200,69.5,0,0,0,23],[0,0,0,23])

    def test_real_camera_solve(self):
        controller = DirectionalController(DirectionalConfig(
            solver_budget_s=1.0, camera=asdict(CameraConfig())))
        result = controller.solve([0,0,100,0,0,np.pi/2,23],
                                  [0,200,100,0,0,0,23], [0,0,0,23])
        self.assertIn(result['solver_status'], ('Solve_Succeeded','Solved_To_Acceptable_Level'))


if __name__ == '__main__':
    unittest.main()
