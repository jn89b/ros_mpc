"""Wind-aware navigation dynamics, clearance and real solver regressions."""
from dataclasses import replace
from math import pi
import unittest
import casadi as ca
import numpy as np
from ros_mpc.navigation import (NavigationConfig, NavigationModel, NavigationController,
    attitude_state, wind_kinematics, projected_pole_distance_lower_bound_squared)


def config(**values):
    return NavigationConfig(bank_lag=True, navigation_wind_compensation=True,
        navigation_guard_projection=True, navigation_reduce_heading_state=True,
        target_exclusion={'geometry':'finite_cylinder', 'target_height_m':60.,
                          'target_offset_east_m':1000.},
        horizon=5, solver_budget_s=2., **values)


class WindNavigationTests(unittest.TestCase):
    def test_zero_wind_matches_historical_dynamics_and_attitude(self):
        old = NavigationModel(NavigationConfig(bank_lag=True))
        new = NavigationModel(config())
        for course in (-pi+.01, 0., pi/2, pi-.01):
            state = [0,0,67,.1,-1.,course,23.,.03]
            control = [course+.1,68,22]
            np.testing.assert_allclose(np.asarray(new.function(state+[0,0],control))[:8],
                                       old.function(state,control), atol=1e-12)
            np.testing.assert_allclose(attitude_state(ca.DM(state+[0,0]),True),
                                       attitude_state(ca.DM(state),True), atol=1e-12)

    def test_wind_triangle_heading_and_turn_rate(self):
        model=NavigationModel(config())
        for east,north in ((0,-3),(3,0),(0,3),(-3,2)):
            state=ca.DM([0,0,67,.2,0,pi/2,23,0,east,north])
            velocity,heading=wind_kinematics(state)
            air=np.array([23*np.cos(float(heading)),23*np.sin(float(heading))])
            np.testing.assert_allclose(np.array(velocity).ravel()[:2]-[east,north],air,atol=1e-12)
            self.assertAlmostEqual(float(velocity[0]),0.)
            expected_speed=north+np.sqrt(23**2-east**2)
            self.assertAlmostEqual(float(velocity[1]),expected_speed)
            derivative=np.array(model.function(state,[pi/2,67,23])).ravel()
            expected_rate=9.81*np.tan(.2)*np.cos(float(heading)-pi/2)/expected_speed
            self.assertAlmostEqual(derivative[5],expected_rate)
            self.assertAlmostEqual(float(attitude_state(state,True)[5]),float(heading))

    def test_crosswind_speed_change_rotates_ground_course_without_bank(self):
        model=NavigationModel(config())
        state=ca.DM([0,0,67,0,0,pi/2,23,0,3,0])
        derivative=np.asarray(model.function(state,[pi/2,67,25])).ravel()
        velocity,heading=wind_kinematics(state)
        # Differentiate the air + wind vector with fixed air heading.
        epsilon=1e-5
        va=23+epsilon*derivative[6]
        next_course=np.arctan2(va*np.sin(float(heading)),va*np.cos(float(heading))+3)
        self.assertAlmostEqual(derivative[5],(next_course-pi/2)/epsilon,places=7)
        self.assertGreater(derivative[5],0.)

    def test_recorded_headwind_clearance_uses_ground_velocity(self):
        position=[21.971464730200253,1988.502154842811,69.07942890404463]
        top=ca.DM([21.105851544459362,2024.531699931902,60.04061606865227])
        velocity=np.array([-.06520460004195418,19.260041309561768,-3.123535725398505])
        tas=22.49021725444161
        course=np.arctan2(velocity[1],velocity[0])
        # Any consistent measured heading reconstructs the original ground velocity.
        heading=pi/2
        wind=velocity[:2]-np.sqrt(tas**2-velocity[2]**2)*np.array([np.cos(heading),np.sin(heading)])
        state=ca.DM(position+[0,velocity[2],course,tas,0,*wind])
        predicted,_=wind_kinematics(state)
        np.testing.assert_allclose(np.array(predicted).ravel(),velocity,atol=1e-12)
        def clearance(v):
            return float(projected_pole_distance_lower_bound_squared(state[:3],v,top,1,60))
        self.assertAlmostEqual(clearance(predicted),clearance(ca.DM(velocity)))
        # Conservative capsule rejects this near-abort state; do not hide the guard.
        self.assertLess(clearance(predicted),3.001**2)

    def test_reduced_solver_freezes_wind_and_refreshes_warm_rollout(self):
        c=config(navigation_control_blocks='1,2,2')
        controller=NavigationController(c)
        historical=NavigationController(replace(c,navigation_wind_compensation=False))
        self.assertEqual(len(controller.problem.solver.indices),len(historical.problem.solver.indices))
        state=[0,0,67,0,0,pi/2,23,0,3,-2]
        target=[0,100,67,0,0,pi/2,23,0,0,0]
        for east in (3.,2.):
            state[8]=east
            result=controller.solve(state,target,[pi/2,67,23])
            states=result['solution']['states']
            np.testing.assert_allclose(states['wind_east'],east)
            np.testing.assert_allclose(states['wind_north'],-2.)
            self.assertGreater(states['y'][-1],9.)  # Five 0.1 s intervals.
        self.assertEqual(result['initial_guess_mode'],'shifted')
        controller.reset()
        self.assertIsNone(controller._warm_controls)

    def test_recorded_headwind_rejects_infeasible_initial_forecast(self):
        import json
        from pathlib import Path
        data=json.loads((Path(__file__).parent/'fixtures/navigation-wind-rejection.json').read_text())
        values=data['config'];values.pop('controller_kind');values['solver_budget_s']=1.
        controller=NavigationController(NavigationConfig(**values))
        request=data['request'];state=ca.DM(request['state'])
        target=ca.DM(request['target'][:3])+controller.problem.camera.offset
        distance=float(projected_pole_distance_lower_bound_squared(
            state[:3],wind_kinematics(state)[0],target,1.,60.))
        self.assertLess(distance,3.001**2)
        with self.assertRaisesRegex(ValueError,'solver:'):
            controller.solve(request['state'],request['target'],request['control'])
        self.assertIsNone(controller._warm_controls)

    def test_invalid_estimate_and_configuration_reject(self):
        for flags in ({'navigation_wind_compensation':1},
                      {'navigation_wind_compensation':True},
                      {'navigation_wind_compensation':True,'bank_lag':True}):
            with self.assertRaises(ValueError):NavigationConfig(**flags)
        controller=NavigationController(config())
        for wind in ([11,11],[float('nan'),0],[20,0]):
            with self.assertRaisesRegex(ValueError,'wind estimate'):
                controller.solve([0,0,67,0,0,0,23,0,*wind],[0]*10,[0,67,23])
            self.assertIsNone(controller._warm_controls)
