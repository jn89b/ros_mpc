# ROS MPC

## Directional controller integration

`ros_mpc.directional.DirectionalController` extracts the directional script's model
and objective behind OptiTraj's `solve`/`get_solution` API. `directional_traj.py`
uses it, and the autonomy stack's optional `directional_mpc` strategy runs it in
`ros_mpc.worker.SolverWorker` without ROS IO in the solver process.

Run `python3 scripts/check_mpc.py` from this checkout with NumPy, CasADi and the
sibling OptiTraj source available. The runner selects only `test_mpc_*.py`; legacy
Commander tests open a MAVLink connection and are deliberately excluded. The same
tests are registered with CMake/colcon. At the workspace root,
`scripts/check_mpc.sh --build --benchmark` runs the Docker/ROS validation harness.

This adapter preserves the legacy objective, including its known repeated-cost
accumulation defect. An optional experimental camera objective adds a smooth rectangular-frustum visibility reward. Optional target exclusion bounds and solver JSONL recording support the separate Tiguar study; these are disabled in the baseline profile.
The existing standalone scripts retain their legacy ROS interfaces and external
dependencies; they are not launched alongside the autonomy stack. Review the root
`docs/mpc-integration.md` for timing results and compatibility limits.

## Package Requirements
- Requires the following packages:
    - drone_ros
    - drone_interfaces


The optical sensor is called **payload** in new study reports and plots. Existing
`camera` API names remain for compatibility. `TargetExclusionConfig.geometry`
accepts `sphere` (unchanged default) or `vertical_cylinder`. The cylinder uses
horizontal separation at every predicted knot, regardless of height, with the
same speed-bound padding. The aircraft radius remains a provisional envelope.

`finite_cylinder` additionally accepts positive `target_height_m` (default 60 m).
Its target point is the top center, with the base one height below it. Constraint
distance is measured to the entire solid pole, then expanded by the aircraft
radius, clearance margin and unchanged inter-knot padding. This permits flight
over the top with sufficient vertical clearance; it does not require lateral
separation above the cap. The legacy objective and other geometry modes remain
unchanged. See the root `docs/mpc-close-pole-study.md` for tests and flight limits.

## Opt-in additive objective

`DirectionalConfig.objective_mode` accepts `legacy` (unchanged default),
`tracking` (corrected additive normalized waypoint/trim-control/slew cost), or
`range_boresight` (tracking plus direct payload range, 1-cos(boresight), and soft
range-bound penalties). The last mode requires `camera` geometry. Startup weights
are validated by `PayloadCostConfig`, supplied as `objective_weights`. Pole
clearance remains a hard constraint. FOV is measured separately; range time does
not imply FOV containment. The legacy unused yaw control remains regularized.
See `docs/payload-objective-audit.md` for the change audit.

## Primal warm start

`DirectionalController` now starts from an RK4 prediction of bounded controls.
After a valid solve it reuses controls shifted by elapsed time and predicts
states again from the current measurement. `DirectionalConfig(warm_start=False)`
keeps the old constant seed for offline comparisons. The seed is not a command
and must not bypass result validation. Failures, changed targets, expired
horizons and worker route/input resets discard it. The worker permits reuse only
when its previous result was accepted and is still fresh at submission. No dual
multipliers are reused. See root `docs/mpc-warm-start.md` for measured limits.

## Kinematic lag settings

`DirectionalConfig` exposes `roll_time_constant_s`, `pitch_time_constant_s` and
`speed_time_constant_s` with unchanged defaults 0.2, 0.1 and 0.15 seconds.
Values must be finite, positive and greater than `dt_s / 2.785` for stable RK4
lag integration. Guidance forwards the startup/read-only parameters
`mpc_roll_time_constant_s`, `mpc_pitch_time_constant_s` and
`mpc_speed_time_constant_s`. These configure the existing model expressions;
measure aircraft response separately before selecting calibrated values. See the
root `docs/mpc-time-constant-config.md` for the API and regression audit.

## Experimental navigation command controller

`ros_mpc.navigation.NavigationController` uses course/direction, altitude and
speed setpoints with provisional finite closed-loop response and turn/climb/
acceleration limits. The worker selects it with `controller_kind: navigation`;
the default remains `directional`. It assumes zero wind and coordinated flight,
with approximate predicted bank/pitch for payload geometry. Measured turn/climb
rates outside the envelope fail explicitly. See
[the interface, assumptions and validation audit](docs/navigation-command-audit.md)
before using this opt-in model. No constants have been fitted to an aircraft.

Minimal ROS-independent usage (requires NumPy, CasADi and sibling OptiTraj):

```python
from math import pi
from ros_mpc.navigation import NavigationConfig, NavigationController

controller = NavigationController(NavigationConfig(objective_mode="tracking"))
result = controller.solve(
    [0, 0, 60, 0, 0, pi/2, 23],       # E,N,up,turn rate,climb rate,course,airspeed
    [0, 400, 60, 0, 0, pi/2, 23],     # goal in the same altitude datum
    [pi/2, 60, 23],                    # previous course,altitude,airspeed command
)
commands = result["solution"]["controls"]  # direction_cmd, altitude_cmd, airspeed_cmd
```

The optimizer parameter vector is `[state7, target7, previous_control3]` (P17).
Only the navigation problem extends parameters; OptiTraj remains unchanged.
The first slew cost uses the supplied previous command. Primal controls have
shape `(3, horizon)` and reuse the existing time-shifted rollout/reset lifecycle.
The caller must still enforce freshness, authority and result rejection before
using any command. For interval `k`, use `floor(age/dt)` without extrapolation.

## Navigation bank response (opt-in)

`NavigationConfig(bank_lag=True)` uses eight states: ENU position (relative-home
altitude), left-positive bank, climb rate, ground course, airspeed, and measured
heading-minus-course offset. The offset is frozen over each short prediction
and refreshed at each solve. It is not a wind or sideslip dynamics model.

The course command drives a smooth bank demand bounded by both `max_roll_rad`
and `atan(lateral_acceleration_limit_mps2/9.81)`. A first-order bank response uses
`bank_time_constant_s` (default 0.5 s); course rate is
`9.81*tan(bank)/sqrt(airspeed**2-climb_rate**2)`. The course-to-bank gain defaults
to 50 degrees per radian of course error, matching the inspected guided P gain's
units, but omits its filters. These are provisional closed-loop assumptions.

Measured/predicted bank must remain inside `max_roll_rad`; the tighter command
cap does not reject a valid transient bank state. No state margin is added.
The old `direction_time_constant_s`, `turn_rate_time_constant_s`, and
`maximum_turn_rate_rad_s` apply only when `bank_lag=False`. The new mode does not
use yaw rate as course rate. Pole constraints index the target after all eight
measured states; tests cover this parameter offset and warm starts.

In bank mode, `maximum_climb_rate_mps` bounds the requested vertical response.
The measured/predicted climb state is bounded by
`minimum_speed_mps*sin(max_pitch_rad)`, so a lag transient can return toward the
commanded rate without exceeding the existing predicted pitch envelope. Measured
pitch is also checked by the stack. This separation follows the first pilot's
recorded −3.23345 m/s descent through a 3 m/s requested-response cap.


## Reduced navigation solver experiment

NavigationConfig accepts `navigation_reduce_heading_state=True` with bank lag
and optional `navigation_control_blocks="1,1,2,3,4,4"` for a 15-interval horizon.
The constant measured heading offset becomes an NLP parameter, while shared later
commands reduce independent control variables. Defaults preserve the earlier NLP.
Full output trajectories, bounds, dynamics and exclusion checks remain unchanged;
blocking deliberately restricts the candidate controls. See
[the audit](docs/navigation-command-audit.md) and the root navigation study.

## Optional navigation projection constraint

`NavigationConfig(navigation_guard_projection=True)` requires finite-cylinder
exclusion. It constrains distance to a capsule that encloses the finite pole
along two seconds of frozen velocity at every predicted knot. The closest point
uses horizontal and vertical coordinates at the same time. This replaces the
previous separate minima, which could incorrectly exclude a feasible overflight.
The capsule adds up to one pole radius of conservatism above the flat cap.
The independent SITL projection guard is unchanged.

In this opt-in mode, swept capsule constraints also check the straight segment
between consecutive prediction knots. They replace the legacy speed-based knot
padding with a continuous-model chord-deviation allowance, `a_max*dt²/8`, plus
1 mm. The acceleration bound uses the configured state and response bounds.
This is not a bound on aircraft/model mismatch or RK4 integration error. The
frozen-velocity constraints retain a 1 mm numerical allowance. The default is
false, and other profiles retain their original path constraints. Neither model
constraint is an aircraft safety guarantee.

The default worker age limit remains 50 ms. `WorkerSettings(deadline_s=0.5)`
is supported for the explicitly selected, more lenient simulation experiment.
Repeated commands retain the original request time. Results older than the
selected limit remain rejected; this does not establish real-time performance.

With guard projection enabled, initial guesses are checked against pole
constraints and state bounds. If a shifted or previous-command rollout violates
those constraints, the controller also tries a level, route-aligned rollout from
the measured state and uses it only when its violation is lower. Valid warm
starts are retained. The trace records `route_rollout` when this repair is used;
the seed is never sent as a command. Optimization and result validation still
apply, and neither seed guarantees convergence.


## Optional range-time flythrough objective

`NavigationConfig(navigation_dwell_weight=100., navigation_payload_flythrough=True)`
adds a smooth range-occupancy reward to `range_boresight` mode. It requires a
payload configuration. The score is `0.5*(1+tanh((R²-r²)/(0.2*R²)))`, where
`r` is payload slant range and `R` is maximum usable range. The stage cost
subtracts weight times score. The fixed-dt horizon mean is proportional to
predicted time in range; FOV is deliberately measured separately.

The optional flythrough completion condition uses measured position projected
along the route course: once more than R past the observation target, the
payload costs and reward are disabled for that solve. Tracking, speed preference,
control/slew costs, all constraints and solver validation remain. No command is
substituted or sent outside MPC. This avoids an unnecessary post-pass return
turn in a single-pass mission. It is not an observation-complete latch: route
geometry determines the condition each solve. Both options default off/zero.

### Experimental dwell integration

Navigation supports startup-only `navigation_dwell_integration` (ROS parameter
`mpc_navigation_dwell_integration`): `endpoint` preserves historical scoring;
`midpoint4` averages range occupancy at four midpoints of each predicted payload-origin
chord. It includes the forward sensor offset and leaves other costs and constraints
unchanged. This is objective quadrature, not a change to the dynamics integrator.
Traces record the selection; historical traces without it use endpoint scoring.

Navigation also supports startup-only `navigation_dwell_mode` (ROS parameter
`mpc_navigation_dwell_mode`): `range` preserves historical dwell; opt-in
`range_fov` rewards the existing smooth joint range/rectangular-frustum visibility.
It uses the configured fixed payload elevation and the selected endpoint or
four-midpoint quadrature. Hard measured visibility remains separate from this
smooth surrogate. See the workspace tilted-payload study for validation/results.

### Optional usable-view alignment reward

Startup-only `navigation_alignment_weight` (ROS prefix `mpc_`) defaults to zero.
It subtracts `weight * smooth_visibility * exp(-(1-cos(beta))/(1-cos(reference)))`
from each payload stage cost, using the selected endpoint or midpoint4 quadrature.
`navigation_alignment_reference_deg` defaults to 10 degrees, the angular 1/e
width, separate from hard FOV and reporting tolerances. This adds to existing
dwell, rather than rewarding alignment outside usable range.

`navigation_payload_pitch_bias_deg` defaults to zero; a finite correction within
±15 degrees affects the predicted body pitch used by payload geometry only.
It changes neither aircraft dynamics/collision constraints nor the physical mount
or truth-based metrics. This constant is an approximation, not a fitted attitude
model. All new fields are recorded in solver traces; historical missing fields
mean zero reward, 10-degree width and zero correction. Existing defaults remain.

### Moving-target relative velocity weight

Startup-only `navigation_relative_velocity_weight` (ROS prefix `mpc_`) defaults
to zero. Positive finite weights require moving-target mode. Each prediction
endpoint adds the squared ENU ground velocity difference from the target,
normalized by (1 m/s)^2 and multiplied by this weight. The existing horizon mean,
cruise preference, payload terms and constraints remain. Ground velocity includes
estimated wind. Zero preserves static and previous moving-target objectives.
The study CLI exposes `--navigation-relative-velocity-weight`; manifests and
solver configuration traces retain its value for reconstruction and audits.

### Moving payload viewpoint objective

Startup-only `navigation_follow_position_weight` (ROS prefix `mpc_`, default 0)
adds squared position error in metres from a target-relative payload viewpoint.
The point is `target - navigation_follow_range_m * boresight`, with the nominal
level-body boresight rotated to the target's horizontal motion direction. Range
defaults to 8 m. Zero horizontal target velocity uses route course. Predicted
payload origin includes attitude and the nose offset. This geometric reference
is not a guarantee of actual boresight alignment or clearance; existing constraints
remain. A positive weight requires moving-target payload mode and a reference
range outside the exclusion radius and inside payload range.

`navigation_command_speed_reserve_mps` (default 0) optionally raises only the
optimizer's command lower bound, leaving the measured speed envelope unchanged.
It is a conservative command reserve, not a plant undershoot guarantee. Both
features are opt-in, validated, startup-only and recorded in solver traces.

Startup-only `navigation_altitude_control_weight` (ROS prefix `mpc_`, default 0)
lets the navigation objective set altitude-reference cost independently from
course-reference cost. A positive value replaces only the altitude term with
`weight * ((altitude_cmd - route_altitude)/100 m)^2`. Zero preserves the shared
control weight, including historical traces. This prevents a strong altitude
preference from also blocking lateral correction. It changes no bounds or gates.

### Attitude-aware following viewpoint (opt-in)

`navigation_follow_frame` (ROS prefix `mpc_`) defaults to `target_track`,
including historical records where the setting is absent. `payload_attitude`
requires moving-target mode and replaces only the existing following-position
cost. It uses predicted bank, air heading from the wind triangle, and optical
pitch including the configured pitch correction. The physical nose offset uses
uncorrected body pitch; the optical correction must not move the payload mount.

The cost is `weight * ||target - payload_origin - follow_range * boresight||²`.
Equivalently it is `weight * ((range-follow_range)² +
2*range*follow_range*(1-cos(boresight_error)))`. It favors the configured range
and alignment together. It is a soft objective, not a guarantee of visibility.
The weight, horizon, wind estimator, speed bounds and collision gates are unchanged.

The setting is startup-only, forwarded by `--navigation-follow-frame` in both
study harnesses, and saved in configurations and solver traces. Resume checks
reject a changed frame. Independent objective reconstruction supports both frames.
See the root navigation study for wind-test evidence and limitations.

## Optional azimuth-omnidirectional payload

`CameraConfig.coverage_pattern="azimuth_omni"` models a 360-degree horizontal
band with configurable vertical width. Set `horizontal_fov_deg=360` and
`elevation_deg=0`; body roll/pitch rotate the band. Default `directional` retains
the rectangular frustum. Ring following requires `navigation_follow_frame` set
to `payload_attitude`. See [pattern audit](docs/payload-pattern-audit.md).
