"""Range quadrature regression: geometry, phase sensitivity and compatibility."""
import unittest
import casadi as ca
import numpy as np
from ros_mpc.camera import CameraConfig, geometry
from ros_mpc.navigation import (NavigationConfig, payload_origin,
                               midpoint_range_occupancy, range_occupancy, midpoint_visible_occupancy)


class DwellIntegrationTests(unittest.TestCase):
    def test_joint_mode_and_tilted_payload_gate(self):
        self.assertEqual(NavigationConfig().navigation_dwell_mode, 'range')
        self.assertEqual(NavigationConfig(navigation_dwell_mode='range_fov').navigation_dwell_mode, 'range_fov')
        for value in ('fov', '', None, float('nan')):
            with self.assertRaises(ValueError):
                NavigationConfig(navigation_dwell_mode=value)
        camera = CameraConfig(elevation_deg=-45., maximum_range_m=10.)
        state = ca.DM([0,0,60,0,0,0,23])
        aligned = ca.DM([5.01,0,55.])
        forward = ca.DM([7.01,0,60.])
        behind = ca.DM([-5.,0,55.])
        outside = ca.DM([15.01,0,45.])
        reward = lambda target: float(midpoint_visible_occupancy(state,state,target,camera))
        self.assertGreater(reward(aligned), .99)
        for target in (forward, behind, outside):
            self.assertLess(reward(target), .01)
        self.assertAlmostEqual(reward(aligned), float(geometry(state,aligned,camera)[1]))

    def test_joint_midpoint_heading_wrap_and_nose_offset(self):
        camera = CameraConfig(elevation_deg=-45., offset_forward_m=.7, maximum_range_m=10.)
        start = ca.DM([0,0,60,.1,.05,np.pi-.03,23])
        end = ca.DM([-.2,0,60,.15,.1,-np.pi+.03,23])
        target = ca.DM([-5,0,55])
        value = float(midpoint_visible_occupancy(start,end,target,camera))
        self.assertGreater(value,.9)
        end[5] += 2*np.pi
        self.assertAlmostEqual(value, float(midpoint_visible_occupancy(start,end,target,camera)), places=12)
        self.assertAlmostEqual(value, float(midpoint_visible_occupancy(end,start,target,camera)), places=12)

    def test_configuration_defaults_and_invalid_values(self):
        self.assertEqual(NavigationConfig().navigation_dwell_integration, 'endpoint')
        self.assertEqual(NavigationConfig(navigation_dwell_integration='midpoint4').navigation_dwell_integration,
                         'midpoint4')
        for value in ('midpoint', '', None, 4, float('nan')):
            with self.subTest(value=value), self.assertRaises(ValueError):
                NavigationConfig(navigation_dwell_integration=value)

    def test_origin_matches_geometry_and_heading_wrap(self):
        camera = CameraConfig(offset_forward_m=.7)
        target = ca.DM([7., -2., 4.])
        for pitch in (-.3, 0., .4):
            for bank in (-.5, .2):
                state = ca.DM([1., 2., 3., bank, pitch, np.pi-.01, 23.])
                origin = payload_origin(state, camera.offset_forward_m)
                distance = geometry(state, target, camera)[2]
                self.assertAlmostEqual(float(ca.sumsqr(target-origin)+1e-8), float(distance**2), places=10)
                wrapped = ca.DM(state)
                wrapped[5] -= 2*np.pi
                np.testing.assert_allclose(payload_origin(wrapped, camera.offset_forward_m), origin, atol=1e-12)

    def test_stationary_segment_and_reversal(self):
        point, end, target = ca.DM([6,0,0]), ca.DM([12,0,0]), ca.DM.zeros(3)
        self.assertAlmostEqual(float(midpoint_range_occupancy(point, point, target, 10.)),
                               float(range_occupancy(36+1e-8, 10.)))
        self.assertAlmostEqual(float(midpoint_range_occupancy(point, end, target, 10.)),
                               float(midpoint_range_occupancy(end, point, target, 10.)))

    def test_midpoints_reduce_straight_pass_grid_phase_error(self):
        endpoint, midpoint, dense = [], [], []
        target = ca.DM.zeros(3)
        knots = np.linspace(0., 3., 16)
        fine = np.linspace(0., 3., 6001)
        for crossing in np.linspace(1.4, 1.6, 41):
            points = [ca.DM([23*(t-crossing), 6., 0.]) for t in knots]
            endpoint.append(.2*sum(float(range_occupancy(ca.sumsqr(p)+1e-8, 10.)) for p in points[1:]))
            midpoint.append(.2*sum(float(midpoint_range_occupancy(a,b,target,10.))
                                    for a,b in zip(points[:-1],points[1:])))
            squared = (23*(fine-crossing))**2+36+1e-8
            dense.append(np.trapz(.5*(1+np.tanh((100-squared)/20)), fine))
        self.assertGreater(np.ptp(endpoint), .09)
        self.assertLess(np.max(np.abs(np.array(midpoint)-dense)), 2e-5)
        self.assertLess(np.ptp(midpoint), .001)
