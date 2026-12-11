"""Wind-aware viewing-position cost: geometry, defaults and feasibility limits."""
from dataclasses import replace
from math import pi
import unittest
import casadi as ca
import numpy as np
from ros_mpc.camera import CameraConfig, geometry
from ros_mpc.navigation import (NavigationConfig, following_position_cost,
                                attitude_state, payload_origin, wind_kinematics)


def optical_reference(state, camera, bias):
    """Independent NumPy FLU-to-ENU rotation, including bank and nose position."""
    attitude=np.array(attitude_state(ca.DM(state),True)).reshape(-1)
    roll,pitch,yaw=-attitude[3],-(attitude[4]+bias),attitude[5]
    cx,sx,cy,sy,cz,sz=np.cos(roll),np.sin(roll),np.cos(pitch),np.sin(pitch),np.cos(yaw),np.sin(yaw)
    rotation=np.array([[cz,-sz,0],[sz,cz,0],[0,0,1]]) @ np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]]) @ np.array([[1,0,0],[0,cx,-sx],[0,sx,cx]])
    az,el=np.radians([camera.azimuth_deg,camera.elevation_deg])
    axis=rotation @ [np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),np.sin(el)]
    physical_pitch=attitude[4]
    origin=state[:3]+camera.offset_forward_m*np.array([np.cos(physical_pitch)*np.cos(yaw),np.cos(physical_pitch)*np.sin(yaw),np.sin(physical_pitch)])
    return origin,axis


class FollowFrameTests(unittest.TestCase):
    def test_recorded_headwind60_infeasible_input_is_rejected(self):
        import json
        from pathlib import Path
        from ros_mpc.navigation import NavigationController, projected_sphere_distance_squared
        fixture = json.loads((Path(__file__).parent/'fixtures/navigation-wind-head60-rejection.json').read_text())
        values = fixture['config'].copy()
        values.pop('controller_kind')
        values['solver_budget_s'] = 1.
        state = ca.DM(fixture['request']['state'])
        distance = float(ca.sqrt(projected_sphere_distance_squared(
            state[:3]-state[10:13], wind_kinematics(state)[0]-state[13:16])))
        self.assertAlmostEqual(distance, 3.9497698670026122)
        self.assertLess(distance, 4.)
        controller = NavigationController(NavigationConfig(**values))
        request = fixture['request']
        with self.assertRaisesRegex(ValueError, 'solver:'):
            controller.solve(request['state'], request['target'], request['control'])
        self.assertIsNone(controller._warm_controls)

    def test_historical_default_and_invalid_configuration(self):
        self.assertEqual(NavigationConfig().navigation_follow_frame,'target_track')
        for value in ('unknown','',True,None):
            with self.assertRaises(ValueError):NavigationConfig(navigation_follow_frame=value)
        with self.assertRaisesRegex(ValueError,'moving target'):
            NavigationConfig(navigation_follow_frame='payload_attitude')

    def test_wind_bank_pitch_offset_and_heading_wrap(self):
        camera=CameraConfig(minimum_range_m=0.,maximum_range_m=10.,elevation_deg=-45.,azimuth_deg=12.,offset_forward_m=.7)
        for crosswind in (-3.,0.,3.):
            for bank in (-.3,0.,.3):
                state=np.array([0.,0.,67.,bank,1.,pi/2,23.,.05,crosswind,-3.,0.,10.,60.,0.,20.,0.])
                origin,axis=optical_reference(state,camera,np.radians(2))
                state[10:13]=origin+8.*axis
                cost=lambda x: float(following_position_cost(ca.DM(x),camera,8.,pi/2,'payload_attitude',np.radians(2)))
                self.assertAlmostEqual(cost(state),0.,places=10)
                state[10:13]+=np.array([1.,0.,0.])
                self.assertAlmostEqual(cost(state),1.,places=10)
                state[5]+=2*pi
                self.assertAlmostEqual(cost(state),1.,places=10)

    def test_calm_level_agrees_with_historical_cost(self):
        camera=CameraConfig(elevation_deg=-45.)
        state=ca.DM([0,0,67,0,0,pi/2,23,0,0,0,1,8,60,0,20,0])
        self.assertAlmostEqual(float(following_position_cost(state,camera,9.5,pi/2)),
            float(following_position_cost(state,camera,9.5,pi/2,'payload_attitude')),places=10)

    def test_crosswind_reference_tracks_air_heading_not_target_course(self):
        camera=CameraConfig(elevation_deg=-45.)
        for wind in (-3.,3.):
            state=np.array([0.,0.,67.,0.,0.,pi/2,23.,0.,wind,0.,0.,8.,60.,0.,20.,0.])
            origin,axis=optical_reference(state,camera,0.)
            self.assertLess(axis[0]*wind,0.)
            state[10:13]=origin+9.5*axis
            self.assertAlmostEqual(float(following_position_cost(ca.DM(state),camera,9.5,pi/2,'payload_attitude')),0.,places=10)
            self.assertGreater(float(following_position_cost(ca.DM(state),camera,9.5,pi/2)),.5)

    def test_speed_matching_requirement_is_ground_relative(self):
        for wind,speed in [((0.,0.),20.),((0.,-3.),23.),((3.,0.),np.sqrt(409.))]:
            state=ca.DM([0,0,67,0,0,pi/2,speed,0,*wind,0,8,60,0,20,0])
            velocity,_=wind_kinematics(state)
            np.testing.assert_allclose(np.array(velocity).reshape(-1),[0,20,0],atol=1e-12)
        # A 22 m/s command floor cannot maintain these calm/crosswind equilibria.
        self.assertLess(20.,22.)
        self.assertLess(np.sqrt(409.),22.)
