"""Moving-target prediction, relative clearance, quadrature and solver contracts."""
from dataclasses import replace
from math import pi
import unittest
import casadi as ca
import numpy as np
from ros_mpc.navigation import (NavigationConfig, NavigationController, NavigationModel,
    projected_sphere_distance_squared, midpoint_visible_occupancy, wind_kinematics, relative_velocity_cost)
from ros_mpc.camera import CameraConfig, geometry


def moving_config(**values):
    return NavigationConfig(bank_lag=True,navigation_wind_compensation=True,
        navigation_moving_target=True,navigation_guard_projection=True,
        navigation_reduce_heading_state=True,navigation_control_blocks='1,2,2',
        target_exclusion={'geometry':'sphere','target_radius_m':1.,'aircraft_radius_m':3.,'clearance_margin_m':0.},
        horizon=5,dt_s=.2,solver_budget_s=2.,**values)


class MovingTargetTests(unittest.TestCase):
    def test_relative_velocity_cost_uses_ground_speed_and_all_axes(self):
        state=ca.DM([0,0,67,0,0,0,23,0,-3,0,20,0,60,20,0,0])
        self.assertAlmostEqual(float(relative_velocity_cost(state)),0.,places=10)
        state[8]=0.
        self.assertAlmostEqual(float(relative_velocity_cost(state)),9.,places=10)
        state[14]=4.;state[15]=2.
        self.assertAlmostEqual(float(relative_velocity_cost(state)),29.,places=10)
        state[5]=2*pi
        self.assertAlmostEqual(float(relative_velocity_cost(state)),29.,places=10)

    def test_relative_velocity_weight_validation_and_zero_compatibility(self):
        for value in (-1.,float('nan'),float('inf'),True):
            with self.assertRaises(ValueError):moving_config(navigation_relative_velocity_weight=value)
        with self.assertRaisesRegex(ValueError,'moving target'):
            NavigationConfig(navigation_relative_velocity_weight=1.)
        self.assertEqual(NavigationConfig().navigation_relative_velocity_weight,0.)
        self.assertEqual(moving_config().navigation_relative_velocity_weight,0.)

    def test_relative_velocity_cost_reduces_predicted_closing_speed(self):
        config=moving_config(navigation_cruise_speed_weight=.1)
        state=[0,0,67,0,0,pi/2,23,0,0,0,0,60,60,0,20,0]
        goal=[0,1000,67,0,0,pi/2,23]+[0]*9
        old=NavigationController(config).solve(state,goal,[pi/2,67,23])
        new=NavigationController(replace(config,navigation_relative_velocity_weight=1.)).solve(state,goal,[pi/2,67,23])
        self.assertLess(new['solution']['states']['v'][-1],old['solution']['states']['v'][-1])
        self.assertLess(new['solution']['controls']['airspeed_cmd'][0],old['solution']['controls']['airspeed_cmd'][0])

    def test_relative_collision_forecast_matches_analytic_solution(self):
        relative=ca.DM([0,-25,7])
        self.assertAlmostEqual(float(projected_sphere_distance_squared(relative,ca.DM([0,3,0]))),19**2+7**2)
        self.assertAlmostEqual(float(projected_sphere_distance_squared(relative,ca.DM([0,23,0]))),7**2)
        self.assertAlmostEqual(float(projected_sphere_distance_squared(relative,ca.DM.zeros(3))),25**2+7**2)
        self.assertLess(float(projected_sphere_distance_squared(ca.DM([0,-5,0]),ca.DM([0,3,0]))),4**2)

    def test_target_and_aircraft_translation_preserves_visibility(self):
        camera=CameraConfig(minimum_range_m=0.,maximum_range_m=10.,elevation_deg=-45.)
        start=ca.DM([0,0,67,0,0,pi/2,20]);end=ca.DM([0,4,67,0,0,pi/2,20])
        target=ca.DM([0,7,60]);future=target+ca.DM([0,4,0])
        expected=float(geometry(start,target,camera)[1])
        self.assertAlmostEqual(float(midpoint_visible_occupancy(start,end,target,camera,end_target=future)),expected,places=12)
        self.assertNotAlmostEqual(float(midpoint_visible_occupancy(start,end,target,camera)),expected,places=4)

    def test_constant_velocity_eliminated_and_warm_start_preserved(self):
        c=moving_config();controller=NavigationController(c)
        static=NavigationController(replace(c,navigation_moving_target=False,
            target_exclusion={'geometry':'finite_cylinder','target_offset_east_m':1000.}))
        self.assertEqual(len(controller.problem.solver.indices),len(static.problem.solver.indices))
        state=[0,0,67,0,0,pi/2,23,0,0,0,0,25,60,0,20,0]
        target=[0,1000,67,0,0,pi/2,23]+[0]*9
        for north in (25.,27.):
            state[11]=north
            result=controller.solve(state,target,[pi/2,67,23])
            np.testing.assert_allclose(result['solution']['states']['target_y'],north+20*.2*np.arange(6))
            np.testing.assert_allclose(result['solution']['states']['target_vy'],20)
        self.assertEqual(result['initial_guess_mode'],'shifted')

    def test_initial_collision_is_rejected(self):
        controller=NavigationController(moving_config())
        with self.assertRaises(ValueError):
            controller.solve([0,0,67,0,0,pi/2,23,0,0,0,0,2,67,0,20,0],
                [0,1000,67,0,0,pi/2,23]+[0]*9,[pi/2,67,23])
        self.assertIsNone(controller._warm_controls)

    def test_recorded_forecast_rejection_resets_then_recovers(self):
        import json
        from pathlib import Path
        data=json.loads((Path(__file__).parent/'fixtures/navigation-moving-rejection.json').read_text())
        values=data['config'];values.pop('controller_kind');values['solver_budget_s']=1.
        controller=NavigationController(NavigationConfig(**values))
        request=data['request'];state=ca.DM(request['state'])
        distance=float(projected_sphere_distance_squared(
            state[:3]-state[10:13],wind_kinematics(state)[0]-state[13:16]))
        self.assertLess(distance,4.001**2)
        with self.assertRaisesRegex(ValueError,'solver:'):
            controller.solve(request['state'],request['target'],request['control'])
        self.assertIsNone(controller._warm_controls)
        # A later usable input can recover; the failed trajectory is never reused.
        safe=list(request['state']);safe[11]+=100.
        result=controller.solve(safe,request['target'],request['control'])
        self.assertIn(result['solver_status'],('Solve_Succeeded','Solved_To_Acceptable_Level'))
        self.assertEqual(result['initial_guess_mode'],'rollout')

    def test_invalid_profiles_rejected(self):
        for values in ({'navigation_moving_target':1},{'navigation_moving_target':True}):
            with self.assertRaises(ValueError):NavigationConfig(**values)
        with self.assertRaisesRegex(ValueError,'flythrough'):
            moving_config(navigation_payload_flythrough=True)
