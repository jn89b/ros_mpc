"""Offline navigation command model and real optimizer regression checks."""
import unittest
from unittest.mock import patch
from dataclasses import replace
from math import pi

import casadi as ca
import numpy as np

from ros_mpc.navigation import (NavigationConfig, NavigationController, NavigationModel,
                               attitude_state, projected_pole_distance_lower_bound_squared,
                               range_occupancy, flythrough_payload_active)
from ros_mpc.worker import _controller_factory


class NavigationTests(unittest.TestCase):
    def test_recorded_overflight_does_not_combine_different_closest_times(self):
        import json
        from pathlib import Path
        data=json.loads((Path(__file__).parent/'fixtures/navigation-overflight-projection.json').read_text())
        config=dict(data['config']);config.pop('controller_kind');config['solver_budget_s']=1.
        controller=NavigationController(NavigationConfig(**config))
        request=data['request'];s=np.array(request['state']);target=np.array(request['target'])
        pole=target[:3]+np.asarray(controller.problem.camera.offset).reshape(3)
        vh=np.sqrt(s[6]**2-s[4]**2);velocity=ca.DM([vh*np.cos(s[5]),vh*np.sin(s[5]),s[4]])
        distance=float(projected_pole_distance_lower_bound_squared(ca.DM(s[:3]),velocity,ca.DM(pole),1.,60.))
        self.assertGreater(distance,3.001**2)
        result=controller.solve(s,target,request['control'])
        self.assertEqual(result['solver_status'],'Solve_Succeeded')

    def test_recorded_descent_cannot_bypass_initial_projection(self):
        # capsule-r1: a descending 65 m-route request was outside the model's
        # conservative capsule envelope. More solver time must not accept it.
        import json
        from pathlib import Path
        data = json.loads((Path(__file__).parent / 'fixtures/navigation-descending-overflight.json').read_text())
        config = dict(data['config'])
        config.pop('controller_kind')
        config['solver_budget_s'] = 1.
        controller = NavigationController(NavigationConfig(**config))
        request = data['request']
        state = np.array(request['state'])
        target = np.array(request['target'])
        pole = target[:3] + np.asarray(controller.problem.camera.offset).reshape(3)
        horizontal_speed = np.sqrt(state[6]**2-state[4]**2)
        velocity = ca.DM([horizontal_speed*np.cos(state[5]),
                          horizontal_speed*np.sin(state[5]), state[4]])
        distance = float(projected_pole_distance_lower_bound_squared(
            ca.DM(state[:3]), velocity, ca.DM(pole), 1., 60.))
        self.assertLess(distance, 3.001**2)
        with self.assertRaises(ValueError):
            controller.solve(state, target, request['control'])
        self.assertIsNone(controller._warm_controls)
        # Raising the aircraft 2 m, with the pole unchanged, restores this
        # frozen-velocity clearance. This is a geometry test, not flight proof.
        raised = state[:3] + np.array([0., 0., 2.])
        self.assertGreater(float(projected_pole_distance_lower_bound_squared(
            ca.DM(raised), velocity, ca.DM(pole), 1., 60.)), 3.001**2)

    def test_dwell_score_and_route_exit(self):
        self.assertAlmostEqual(float(range_occupancy(100.,10.)),.5)
        self.assertGreater(float(range_occupancy(25.,10.)),float(range_occupancy(81.,10.)))
        self.assertLess(float(range_occupancy(400.,10.)),1e-6)
        target=ca.DM([0,0,60])
        for position,expected in (([0,-100,66],1),([0,9,66],1),([0,11,66],0),([100,0,66],1)):
            self.assertEqual(float(flythrough_payload_active(ca.DM(position),target,pi/2,10.)),expected)
        # The route direction, not the instantaneous aircraft heading, defines exit.
        self.assertEqual(float(flythrough_payload_active(ca.DM([11,0,66]),target,0.,10.)),0.)
        for weight in (-1.,float('nan'),float('inf')):
            with self.assertRaises(ValueError): NavigationConfig(navigation_dwell_weight=weight)
        with self.assertRaises(ValueError): NavigationConfig(navigation_payload_flythrough=True)

    def test_projection_bound_does_not_overestimate_segment_distance(self):
        p, v = ca.MX.sym('p', 3), ca.MX.sym('v', 3)
        top = ca.DM([0.,0.,60.])
        bound = ca.Function('projection_bound', [p,v],
            [projected_pole_distance_lower_bound_squared(p,v,top,1.,60.)])
        rng = np.random.default_rng(64)
        cases = [(np.array([-20.,0.,60.]), np.array([23.,0.,0.])),
                 (np.array([0.,0.,67.]), np.zeros(3)),
                 (np.array([-20.,8.,60.]), np.array([23.,0.,0.]))]
        cases += [(rng.uniform([-50,-50,-10],[50,50,90]),rng.uniform(-30,30,3)) for _ in range(100)]
        for position, velocity in cases:
            points = position + np.linspace(0.,2.,1001)[:,None]*velocity
            side = np.maximum(np.linalg.norm(points[:,:2],axis=1)-1.,0.)
            cap = np.maximum.reduce([points[:,2]-60.,-points[:,2],np.zeros(len(points))])
            sampled = np.min(side**2+cap**2)
            self.assertLessEqual(float(bound(position,velocity)),sampled+1e-9)
        self.assertAlmostEqual(float(bound([-20.,0.,60.],[23.,0.,0.])),0.)
        self.assertAlmostEqual(float(bound([0.,0.,67.],[23.,0.,0.])),(6.-1e-6)**2)

    def test_recorded_zero_climb_transition_converges(self):
        # Pilot v1 stalled at the nonsmooth cap-interval transition, even with
        # a 1 s offline budget. Smooth outward bounds retain conservative geometry.
        controller = NavigationController(NavigationConfig(bank_lag=True, dt_s=.2,
            solver_budget_s=1., navigation_reduce_heading_state=True,
            navigation_control_blocks='1,1,2,3,4,4', navigation_guard_projection=True,
            navigation_cruise_speed_weight=1., objective_mode='range_boresight',
            objective_weights=dict(range_weight=1.,boresight_weight=65.82304782192995,
                waypoint_weight=.05,control_weight=.01,slew_weight=.1,range_violation_weight=0.),
            camera=dict(maximum_range_m=10.,elevation_deg=0.,target_offset_east_m=7.,
                        target_offset_north_m=-275.,target_offset_up_m=0.),
            target_exclusion=dict(geometry='finite_cylinder',target_radius_m=1.,
                aircraft_radius_m=3.,clearance_margin_m=0.,target_height_m=60.,
                target_offset_east_m=7.,target_offset_north_m=-275.,target_offset_up_m=0.)))
        result = controller.solve(
            [17.41269874572754,1755.9207763671875,63.445,.004311419557780275,
             .01647721417248249,1.5604335751639693,22.629236221313477,-.008988529594754269],
            [17.340440969963403,2148.1927555818447,60.001251741886136,0.,0.,1.570793641685733,23.,0.],
            [.8709089552172404,50.00069507142752,23.9945083123884])
        self.assertEqual(result['solver_status'],'Solve_Succeeded')

    def test_projection_cap_gradient_is_continuous_at_zero_climb(self):
        climb = ca.MX.sym('climb')
        distance = projected_pole_distance_lower_bound_squared(
            ca.DM([0.,0.,67.]),ca.vertcat(23.,0.,climb),ca.DM([0.,0.,60.]),1.,60.)
        derivative = ca.Function('cap_gradient',[climb],[ca.jacobian(distance,climb)])
        self.assertLess(abs(float(derivative(-1e-8))-float(derivative(1e-8))),1e-3)

    def test_recorded_infeasible_seed_uses_lower_violation_route_rollout(self):
        import json
        from pathlib import Path
        data = json.loads((Path(__file__).parent/'fixtures/navigation-guard-startup.json').read_text())
        controller = NavigationController(NavigationConfig(**dict(data['config'],solver_budget_s=1.)))
        repaired = 0
        for request in data['requests']:
            state, target, previous = (np.array(request[key]) for key in ('state','target','control'))
            if not request['reuse_solution']:
                controller.reset()
            original, _ = super(NavigationController,controller)._initial_guess(
                state,target,previous,request['submitted_s'])
            guess, mode = controller._initial_guess(state,target,previous,request['submitted_s'])
            if mode == 'route_rollout':
                repaired += 1
                self.assertLess(controller._seed_violation(guess,state,target,previous),
                                controller._seed_violation(original,state,target,previous))
            with patch('ros_mpc.directional.monotonic',return_value=request['submitted_s']):
                result = controller.solve(state,target,previous)
            self.assertEqual(result['solver_status'],'Solve_Succeeded')
        self.assertGreater(repaired,0)
        # A still-feasible shifted solution retains the normal warm start.
        _, mode = controller._initial_guess(state,target,previous,controller._warm_started_s+.01)
        self.assertEqual(mode,'shifted')

    def test_guard_projection_rejects_interior_collision_and_permits_overflight(self):
        config = NavigationConfig(bank_lag=True, horizon=2, dt_s=.2,
            navigation_guard_projection=True, solver_budget_s=1.,
            target_exclusion=dict(geometry='finite_cylinder', target_radius_m=1.,
                target_height_m=60., aircraft_radius_m=3., clearance_margin_m=0.,
                target_offset_east_m=0., target_offset_north_m=0., target_offset_up_m=0.))
        controller = NavigationController(config)
        problem = controller.problem
        # Both projected endpoints clear the pole; the middle intersects it.
        state = np.array([-20., 0., 60., 0., 0., 0., 23., 0.])
        target = np.array([0., 0., 60., 0., 0., 0., 23., 0.])
        command = [0., 60., 23.]
        residuals = ca.Function('guard_residual', [problem.X, problem.U, problem.P],
                                [problem.g[problem.equality_count:]])
        def values(s):
            return np.array(residuals(np.tile(s[:,None], (1,3)),
                np.tile(np.array(command)[:,None], (1,2)), np.r_[s,target,command])).ravel()
        self.assertLess(values(state).min(), 0.)
        # Flying above the finite cap is allowed; no infinite-cylinder shortcut.
        state[2] = 67.
        self.assertGreater(values(state).min(), 0.)
        state[2], state[1] = 60., 7.01
        self.assertGreater(values(state).min(), 0.)
        state[1] = 0.
        with self.assertRaises(ValueError):
            controller.solve(state, target, command)
        self.assertIsNone(controller._warm_controls)

    def test_guard_projection_configuration_is_explicit(self):
        for value in (1, None, 'true'):
            with self.assertRaises(ValueError):
                NavigationConfig(navigation_guard_projection=value)
        with self.assertRaises(ValueError):
            NavigationConfig(navigation_guard_projection=True)
        with self.assertRaises(ValueError):
            NavigationConfig(navigation_guard_projection=True,
                             target_exclusion=dict(geometry='sphere'))

    def test_reduced_solver_preserves_heading_cost_and_full_constraints(self):
        base = NavigationConfig(bank_lag=True, horizon=5, solver_budget_s=1.,
            objective_mode='range_boresight', camera=dict(maximum_range_m=10., elevation_deg=0.),
            target_exclusion=dict(geometry='finite_cylinder', target_radius_m=1.,
                target_height_m=60., aircraft_radius_m=3., clearance_margin_m=3.,
                target_offset_north_m=0., target_offset_up_m=0.))
        state = [0., 0., 65., .03, 0., 1.4, 23., .12]
        target = [0., 120., 60., 0., 0., 1.57, 23., 0.]
        command = [1.4, 65., 23.]
        original = NavigationController(base).solve(state, target, command)
        reduced = NavigationController(replace(base, navigation_reduce_heading_state=True))
        result = reduced.solve(state, target, command)
        self.assertAlmostEqual(original['objective_value'], result['objective_value'], places=5)
        np.testing.assert_allclose(result['solution']['states']['heading_offset'], .12)
        self.assertEqual(len(reduced.problem.solver.indices), 7*6+3*5)
        self.assertEqual(len(reduced.problem.solver.constraint_indices), 7*6+6)
        state[-1] = -.2
        updated = reduced.solve(state, target, command)
        self.assertEqual(updated['initial_guess_mode'], 'shifted')
        np.testing.assert_allclose(updated['solution']['states']['heading_offset'], -.2)
        # An initial pole intersection must remain infeasible after reduction.
        state[:3] = target[:3]
        with self.assertRaises(ValueError):
            reduced.solve(state, target, command)
        self.assertIsNone(reduced._warm_controls)

    def test_blocked_commands_and_warm_rollout(self):
        controller = NavigationController(NavigationConfig(bank_lag=True, horizon=5,
            solver_budget_s=1., navigation_reduce_heading_state=True,
            navigation_control_blocks='1,2,2'))
        state = np.array([0., 0., 65., .03, 0., 1.4, 23., .12])
        target = [0., 120., 60., 0., 0., 1.57, 23., 0.]
        controls = np.array([[1., 1.1, 1.2, 1.3, 1.4], [60.,61.,62.,63.,64.], [21.,22.,23.,24.,25.]])
        x, u = controller.problem.rollout_initial_guess(state, controls)
        np.testing.assert_array_equal(u[:, 1], u[:, 2])
        np.testing.assert_array_equal(u[:, 3], u[:, 4])
        for k in range(5):
            np.testing.assert_allclose(x[:,k+1], np.array(controller.problem._rollout_step(x[:,k], u[:,k])).ravel())
        for _ in range(2):
            result = controller.solve(state, target, [1.4, 65.,23.])
            for values in result['solution']['controls'].values():
                self.assertEqual(values[1], values[2])
                self.assertEqual(values[3], values[4])
        self.assertEqual(result['initial_guess_mode'], 'shifted')
        self.assertEqual(len(controller.problem.solver.indices), 7*6+3*3)

    def test_reduced_solver_timeout_rejects_result_and_resets_seed(self):
        controller = NavigationController(NavigationConfig(bank_lag=True, horizon=5,
            solver_budget_s=1., navigation_reduce_heading_state=True,
            navigation_control_blocks='1,2,2'))
        state = [0., 0., 65., .03, 0., 1.4, 23., .12]
        target = [0., 120., 60., 0., 0., 1.57, 23., 0.]
        command = [1.4, 65., 23.]
        controller.solve(state, target, command)
        # Recorded approach replays hit Maximum_WallTime_Exceeded. Even if a
        # solver provides numerical variables, unsuccessful status is not usable.
        with patch.object(controller.problem.solver, 'stats', return_value={
                'success': False, 'return_status': 'Maximum_WallTime_Exceeded'}):
            with self.assertRaisesRegex(ValueError, 'Maximum_WallTime_Exceeded'):
                controller.solve(state, target, command)
        self.assertIsNone(controller._warm_controls)
        self.assertEqual(controller.solve(state, target, command)['initial_guess_mode'], 'rollout')

    def test_recorded_post_guard_infeasible_state_is_not_a_command(self):
        # Captured after the simplified balanced run's output window ended.
        # The unrestricted NLP also reports infeasible on this measurement.
        # A generous offline budget isolates rejection from wall-time expiry.
        config = NavigationConfig(bank_lag=True, dt_s=.2, solver_budget_s=1.,
            navigation_reduce_heading_state=True, navigation_control_blocks='1,1,2,3,4,4',
            navigation_cruise_speed_weight=1., objective_mode='range_boresight',
            objective_weights=dict(range_weight=1., boresight_weight=65.82304782192995,
                waypoint_weight=.05, control_weight=.01, slew_weight=.1, range_violation_weight=0.),
            camera=dict(maximum_range_m=10., minimum_range_m=0., elevation_deg=0.,
                target_offset_east_m=8.5, target_offset_north_m=-275., target_offset_up_m=0.),
            target_exclusion=dict(geometry='finite_cylinder', target_radius_m=1., target_height_m=60.,
                aircraft_radius_m=3., clearance_margin_m=3., target_offset_east_m=8.5,
                target_offset_north_m=-275., target_offset_up_m=0.))
        controller = NavigationController(config)
        with self.assertRaisesRegex(ValueError, 'solver: Infeasible_Problem_Detected'):
            controller.solve(
                [24.37506866455078,1866.74169921875,64.371,.3059830367565158,
                 -1.9743465185165405,1.4572644777731723,21.241985321044922,-.050503948097416096],
                [17.747212310147283,2189.4461367617405,60.00415408039093,0.,0.,1.570819054488048,23.,0.],
                [3.141322174920756,133.4890803677098,21.238042466203385])
        self.assertIsNone(controller._warm_controls)

    def test_reduction_configuration_validation(self):
        for blocks in ('1,0,14', '1,-1,15', '1,2', '1.0,14', '1,,14', None):
            with self.subTest(blocks=blocks), self.assertRaises(ValueError):
                NavigationConfig(navigation_control_blocks=blocks)
        with self.assertRaises(ValueError):
            NavigationConfig(navigation_reduce_heading_state=True)
        with self.assertRaises(ValueError):
            NavigationConfig(bank_lag=True, navigation_reduce_heading_state=1)

    def test_cruise_cost_replaces_speed_trim_and_tracks_route_reference(self):
        for weight in (0., 1., 2.):
            config = NavigationConfig(horizon=2, navigation_cruise_speed_weight=weight,
                objective_weights=dict(waypoint_weight=0., control_weight=.01, slew_weight=0.))
            controller = NavigationController(config)
            p = controller.problem
            cost = ca.Function('cruise_cost', [p.X, p.U, p.P], [p.compute_total_cost()])
            for reference in (21., 23., 29.):
                state = np.array([0., 0., 60., 0., 0., 0., reference])
                for offset in (-1., 0., 1.):
                    command = np.array([0., 60., reference+offset])
                    actual = float(cost(np.tile(state[:,None], (1,3)),
                        np.tile(command[:,None], (1,2)), np.r_[state,state,command]))
                    expected = (weight if weight else .01/100)*offset**2
                    self.assertAlmostEqual(actual, expected)

    def test_altitude_weight_replaces_shared_term_without_changing_course_cost(self):
        for altitude_weight in (0., 1e7):
            config = NavigationConfig(horizon=2, navigation_altitude_control_weight=altitude_weight,
                navigation_cruise_speed_weight=1.,
                objective_weights=dict(waypoint_weight=0., control_weight=10000., slew_weight=0.))
            p = NavigationController(config).problem
            cost = ca.Function('altitude_cost', [p.X, p.U, p.P], [p.compute_total_cost()])
            state = np.array([0., 0., 67., 0., 0., 0., 23.])
            command = np.array([.02, 68., 23.])
            actual = float(cost(np.tile(state[:,None], (1,3)), np.tile(command[:,None], (1,2)),
                                np.r_[state,state,command]))
            self.assertAlmostEqual(actual, 10000*.02**2 + (altitude_weight or 10000)/100**2)

    def test_altitude_weight_rejects_invalid_settings(self):
        for value in (-1., float('inf'), float('nan'), True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                NavigationConfig(navigation_altitude_control_weight=value)

    def test_cruise_weight_rejects_invalid_settings(self):
        for value in (-1., float('inf'), float('nan'), True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                NavigationConfig(navigation_cruise_speed_weight=value)

    def test_coarse_bank_horizon_recorded_initial_state(self):
        # Recorded pilot startup; generous offline budget verifies formulation,
        # while the separate benchmark records actual runtime failures/timings.
        config = NavigationConfig(bank_lag=True, dt_s=.2, solver_budget_s=1.,
            objective_mode='range_boresight',
            camera=dict(maximum_range_m=10., target_offset_east_m=8.5, target_offset_north_m=-275., target_offset_up_m=0.),
            target_exclusion=dict(geometry='finite_cylinder', target_radius_m=1., target_height_m=60.,
                aircraft_radius_m=3., clearance_margin_m=3., target_offset_east_m=8.5,
                target_offset_north_m=-275., target_offset_up_m=0.))
        controller = NavigationController(config)
        result = controller.solve([17.423679,1756.635986,63.4,.0078055,.0119617,1.5603163,22.6392,-.00904375],
            [17.422354,2155.730171,60.009626,0,0,1.57079965,23,0], [1.5603163,63.4,22.6392])
        self.assertEqual(result['solver_status'], 'Solve_Succeeded')
        self.assertEqual(config.horizon*config.dt_s, 3.)
        self.assertEqual(len(result['solution']['states']['bank']), 16)
    def test_bank_mode_climb_transient_preserves_pitch_envelope(self):
        model = NavigationModel(NavigationConfig(bank_lag=True))
        self.assertEqual(model.climb_command_limit, 3.)
        self.assertAlmostEqual(model.climb_limit, 20*np.sin(pi/12))
        state = [0, 0, 63.096, .285, -3.2334513664, 1.44, 22.052, -.067]
        derivative = np.asarray(model.function(state, [1.44, 50, 23])).ravel()
        self.assertGreater(derivative[4], 0.)  # Returns toward the bounded demand.
        self.assertLess(abs(float(attitude_state(ca.DM(state), True)[4])), pi/12)
        controller = NavigationController(NavigationConfig(bank_lag=True, horizon=5, solver_budget_s=.5))
        result = controller.solve(state, [0, 100, 60, 0, 0, 1.44, 23, 0], [1.44, 60, 23])
        self.assertEqual(result['solver_status'], 'Solve_Succeeded')
        state[4] = -model.climb_limit-.01
        with self.assertRaisesRegex(ValueError, 'model envelope'):
            controller.solve(state, [0, 100, 60, 0, 0, 1.44, 23, 0], [1.44, 60, 23])
    def test_bank_lag_speed_scaling_and_heading_offset(self):
        config = NavigationConfig(bank_lag=True)
        model = NavigationModel(config)
        slow = np.array([0, 0, 65, -.3, 0, 1.4, 22, .1])
        fast = slow.copy()
        fast[6] = 30.
        a = np.asarray(model.function(slow, [.5, 65, 22])).ravel()
        b = np.asarray(model.function(fast, [.5, 65, 30])).ravel()
        self.assertAlmostEqual(a[5]*22, b[5]*30)
        self.assertLess(a[5], -4/30)
        self.assertEqual(a[7], 0.)
        pose = np.asarray(attitude_state(ca.DM(slow), True)).ravel()
        self.assertAlmostEqual(pose[3], -.3)
        self.assertAlmostEqual(pose[5], 1.5)
        self.assertLessEqual(model.bank_command_limit, np.arctan(4/9.81))

    def test_bank_lag_recorded_crossing_solves_and_preserves_warm_start(self):
        controller = NavigationController(NavigationConfig(bank_lag=True, horizon=5, solver_budget_s=.5))
        state = [0, 0, 65, -.30006071925, .066, 1.45, 21.91908, .02]
        target = [0, 100, 65, 0, 0, pi/2, 23, 0]
        first = controller.solve(state, target, [1.45, 65, 23])
        self.assertEqual(first['solver_status'], 'Solve_Succeeded')
        self.assertIn('bank', first['solution']['states'])
        state[-1] = .03
        second = controller.solve(state, target, [1.45, 65, 23])
        self.assertEqual(second['initial_guess_mode'], 'shifted')
        bad = state.copy()
        bad[3] = pi/4+.001
        with self.assertRaisesRegex(ValueError, 'model envelope'):
            controller.solve(bad, target, [1.45, 65, 23])
        self.assertIsNone(controller._warm_controls)

    def test_bank_lag_finite_pole_uses_eight_state_parameter_offset(self):
        config = NavigationConfig(bank_lag=True, horizon=5, solver_budget_s=.5,
            target_exclusion=dict(geometry='finite_cylinder', target_radius_m=1.,
                target_height_m=60., aircraft_radius_m=3., clearance_margin_m=3.,
                target_offset_east_m=0., target_offset_north_m=0., target_offset_up_m=0.))
        controller = NavigationController(config)
        # Initial position lies within the pole. The target starts at P[8], not P[7].
        with self.assertRaises(ValueError):
            controller.solve([50, 60, 60, 0, 0, 0, 23, .2],
                             [50, 60, 60, 0, 0, 0, 23, 0], [0, 60, 23])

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
