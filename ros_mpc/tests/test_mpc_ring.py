"""Azimuth-omnidirectional coverage is a band, not a spherical FOV."""
import unittest
from dataclasses import replace
import casadi as ca
import numpy as np
from ros_mpc.camera import CameraConfig, CameraEvaluator, geometry
from ros_mpc.navigation import following_position_cost


class RingTests(unittest.TestCase):
    def setUp(self):
        self.config = CameraConfig(coverage_pattern='azimuth_omni', horizontal_fov_deg=360.,
                                   elevation_deg=0., maximum_range_m=10., offset_forward_m=.01)
        self.state = [0., 0., 0., 0., 0., 0., 23.]

    def test_all_azimuths_and_rear_visible_without_spherical_coverage(self):
        evaluator = CameraEvaluator(self.config)
        for az in np.linspace(-np.pi, np.pi, 17):
            target = [.01+8*np.cos(az), 8*np.sin(az), 0.]
            self.assertTrue(evaluator.evaluate(self.state, target)['in_view'])
        for target in ([.01,0.,8.], [.01,0.,-8.], [10.02,0.,0.]):
            self.assertFalse(evaluator.evaluate(self.state, target)['in_view'])

    def test_vertical_boundaries_and_error_symmetry(self):
        evaluator = CameraEvaluator(self.config)
        for az in (0., .7, np.pi):
            for el in (-30.001, -29.999, 29.999, 30.001):
                e = np.radians(el)
                target = [.01+8*np.cos(e)*np.cos(az), 8*np.cos(e)*np.sin(az), 8*np.sin(e)]
                value = evaluator.evaluate(self.state, target)
                self.assertEqual(value['in_view'], abs(el)<30)
                self.assertAlmostEqual(value['boresight_error_deg'], abs(el), places=8)

    def test_bank_pitch_rotate_band_and_physical_nose(self):
        state = [10.,20.,30.,-.4,.3,1.2,23.]
        phi, theta, psi = -state[3], -state[4], state[5]
        cx,sx,cy,sy,cz,sz = np.cos(phi),np.sin(phi),np.cos(theta),np.sin(theta),np.cos(psi),np.sin(psi)
        rotation = (np.array([[cz,-sz,0],[sz,cz,0],[0,0,1]]) @
                    np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]]) @
                    np.array([[1,0,0],[0,cx,-sx],[0,sx,cx]]))
        evaluator = CameraEvaluator(self.config)
        for local, visible in (([8.,0.,0.],True),([0.,8.,0.],True),([0.,0.,8.],False)):
            target = np.array(state[:3])+rotation@(np.array(local)+[.01,0.,0.])
            result = evaluator.evaluate(state, target)
            self.assertEqual(result['in_view'], visible)
            self.assertAlmostEqual(result['range_m'],8.)

    def test_symbolic_gradients_finite_on_axis_and_origin(self):
        target = ca.MX.sym('target',3)
        outputs = geometry(ca.DM(self.state),target,self.config)
        fn = ca.Function('ring_gradient',[target],[outputs[1],ca.gradient(outputs[1],target)])
        for t in ([.01,0.,0.],[.01,0.,8.],[8.,0.,0.]):
            self.assertTrue(all(np.isfinite(np.array(v)).all() for v in fn(t)))

    def test_follow_cost_has_no_preferred_azimuth_and_penalizes_vertical_error(self):
        state = np.array([0,0,67,0,0,0,23,0,0,0,8.01,0,67,20,0,0],dtype=float)
        with self.assertRaises(ValueError):
            following_position_cost(ca.DM(state),self.config,8.,0.,'target_track')
        costs = []
        for az in np.linspace(-np.pi,np.pi,9):
            state[10:13] = [.01+8*np.cos(az),8*np.sin(az),67]
            costs.append(float(following_position_cost(ca.DM(state),self.config,8.,0.,'payload_attitude')))
        self.assertLess(np.ptp(costs),1e-10)
        self.assertAlmostEqual(costs[0],0.,places=7)
        state[12] += 3
        self.assertAlmostEqual(float(following_position_cost(ca.DM(state),self.config,8.,0.,'payload_attitude')),9.,places=7)

    def test_validation_and_directional_default(self):
        self.assertEqual(CameraConfig().coverage_pattern,'directional')
        for values in ({'coverage_pattern':'sphere'},{'horizontal_fov_deg':60.},
                       {'elevation_deg':45.},{'vertical_fov_deg':180.},{'vertical_fov_deg':float('nan')}):
            with self.assertRaises(ValueError):replace(self.config,**values)
        directional = CameraEvaluator(CameraConfig(elevation_deg=0., maximum_range_m=10.))
        self.assertFalse(directional.evaluate(self.state,[-8.,0.,0.])['in_view'])
        self.assertTrue(directional.evaluate(self.state,[8.,0.,0.])['in_view'])
