# Navigation command model audit

The opt-in `ros_mpc.navigation.NavigationController` optimizes navigation
setpoints, not attitude or throttle. `worker._controller_factory` accepts
`controller_kind: navigation`; omitted or `directional` retains the existing
controller. No OptiTraj changes were required. The common solver validation now
checks the model's declared dimensions instead of hardcoding four controls.

## Interface and dynamics

State and target vectors contain seven values:
`[east_m, north_m, up_m, turn_rate_rad_s, climb_rate_mps, direction_enu_rad, airspeed_mps]`.
Controls contain three values: `[direction_enu_rad, altitude_m, airspeed_mps]`.
The solution keys are `x,y,z,turn_rate,climb_rate,psi,v` and
`direction_cmd,altitude_cmd,airspeed_cmd`. State, target and command altitude
must use the same origin and bounds. The integration adapter owns conversions.

The external command is course over ground. This model assumes zero wind and
coordinated flight, equating course with heading and airspeed with flight-path
speed. It cannot model crab angle, sideslip, wind drift, angle of attack, stall,
or TECS energy sharing between climb and airspeed. These assumptions require
validation before flight use.

The wrapped direction error divided by `direction_time_constant_s` requests a
bounded turn rate. Turn rate tracks it through `turn_rate_time_constant_s`.
Altitude error divided by `altitude_time_constant_s` requests bounded climb rate;
climb rate tracks it through `climb_time_constant_s`. Airspeed follows
`navigation_speed_time_constant_s` with bounded acceleration. All rate requests and the acceleration request use the smooth bounded limiter
`limit*tanh(request/limit)`. Its small-signal gain is one; at larger requests it
approaches the limit. This avoids hard-clip zero-gradient plateaus in the NLP.
All lags are integrated by RK4. Direction states remain unwrapped across the +/-pi seam;
command bounds are [-pi,pi] and angular costs/errors use atan2(sin,cos).
There remains a nondifferentiable antipodal seam at an exact pi error.

Provisional defaults are direction 2 s, turn-rate .5 s, altitude 5 s, climb 1 s,
airspeed 2 s; maximum turn rate .25 rad/s, climb 3 m/s, acceleration 2 m/s².
These values are hypotheses, not fitted responses. Every new constant must be
finite and positive; time constants must exceed dt/2.785 for RK4 stability.
The inherited legacy roll/pitch/speed lag settings are accepted for configuration
compatibility but do not configure navigation dynamics.

## Attitude, payload and constraints

Payload geometry receives predicted bank `atan(airspeed*turn_rate/g)` and pitch
`asin(climb_rate/airspeed)`. They are coordinated-turn and zero-angle-of-attack
estimates, not independently controlled or measured attitude predictions.
Turn and climb limits are conservatively reduced using maximum speed and roll
limit, and minimum speed and pitch limit. Actual measured rates outside that
model envelope are rejected, never clipped. Envelope margins from the attitude
controller do not enlarge navigation rate bounds.

The additive tracking and range/boresight objectives retain independent payload
range, 1-cos(boresight), and soft range violations. Existing fixed payload geometry
and finite-cylinder solid-distance constraints are reused, including inter-knot
speed padding. The 0–10 m desired payload range and pole radius 1 m, height 60 m,
aircraft radius 3 m plus clearance 3 m are independently configurable; they do not
guarantee that 0–10 m is achievable. Default historical camera and pole offsets
remain unchanged: configure both explicitly for a common physical target.
Visibility remains a separately evaluated quantity, not implied by range cost.

## Solver and lifecycle

The first slew penalty uses the caller-supplied previous navigation command,
passed through three additional optimizer parameters. Primal rollout and elapsed-time shifted warm starts, failure reset, changed-target
reset, solver status checks, finite values and constraint/bound residual checks
are inherited. The persistent worker retains one request in flight, generation
reset and deadline rejection. Default deadline stays 50 ms; deadlines through 200 ms are opt-in.
The earlier 100 ms runs remain separate evidence; the later 200 ms policy does
not renew original request times or relax solver result validation.
A solver budget is not an end-to-end deadline guarantee. Solver failure never
produces a command. The controller has no ROS or vehicle IO.

## Validation

Ran the entire `ros_mpc/scripts/check_mpc.py` suite in the existing
`mide-mpc:attitude-bounds` image with the workspace mounted and Python entrypoint:
50 tests passed. New checks cover finite lag, angular seam crossing, acceleration
and predicted-attitude envelopes, invalid constants, measured-rate rejection,
real tracking solves, shifted seed and reset, worker factory dispatch, and a
real payload/finite-pole solve. Existing tests exercise invalid candidates,
solver-failure resets and worker deadline/generation behavior.

The payload solve uses explicit target offsets and small .01 payload weights
with a .5 s solver budget to establish API/constraint feasibility. An initial
historical-offset target with the default payload configuration exceeded the
iteration limit and was rejected. Neither fixture establishes a flight tuning
or a production deadline. No simulator or aircraft was started, no command was
sent, no ARM64 validation or response fitting was performed.

A further diagnostic used default payload weights, horizon 15, solver budget 1 s,
start `[0,0,125,0,0,0,25]`, goal `[100,275,125,0,0,0,25]`, previous command
`[0,125,25]` and matching payload/pole offsets `[8.5,-275,0]`. It exceeded
the 150 iteration limit and was rejected. No weights or scaling were changed
to make this case pass; this failure occurred with the initial hard-clip limiter. The exact study fixture
below verifies convergence after the smooth-limiter correction, without changing
objective weights or scales.

The exact study fixture uses state `[0,0,60,0,0,pi/2,23]`, goal
`[0,400,60,0,0,pi/2,23]`, prior command `[pi/2,60,23]`, matching target offsets
`[8.5,-275,0]`, range 0–10 m, and the requested pole/aircraft/clearance dimensions.
It also initially exceeded 150 iterations with hard clipping. After replacing
only the dynamic limiter with tanh, default weights solved in 15 iterations,
0.0212 s in one diagnostic run with 1 s budget. A regression test verifies
solver success and every predicted knot's padded finite-pole clearance. This
single timing is not a deadline benchmark. Real spawned-worker navigation
selection, three-control request/JSONL trace, and reset also pass.

## Equations and adapter review fixes

For `S(a,L)=L*tanh(a/L)` and wrapped angular error `W(a)=atan2(sin(a),cos(a))`:

```text
r_request = S(W(course_command-course)/tau_direction, turn_limit)
r_dot = (r_request-r)/tau_turn_rate
course_dot = r
climb_request = S((altitude_command-up)/tau_altitude, climb_limit)
climb_dot = (climb_request-climb)/tau_climb
up_dot = climb
airspeed_dot = S((airspeed_command-airspeed)/tau_speed, acceleration_limit)
horizontal_speed = sqrt(airspeed²-climb²)
east_dot = horizontal_speed*cos(course)
north_dot = horizontal_speed*sin(course)
```

The guidance adapter now checks the same measured speed, altitude, turn-rate and
climb-rate envelope synchronously, so a previous fresh solution cannot mask a
new out-of-envelope measurement. The local-to-relative-home altitude translation
persists across ordinary resets and input loss. An origin change greater than
0.5 m rejects that route persistently, even after reset; a new trajectory ID is
required to establish a new translation.

To prevent moving pursuit headings from invalidating every warm target, the MPC
goal direction uses an explicit route point course when present, otherwise the
fixed preceding segment bearing. For the first point without a predecessor it
latches the initial guidance bearing. Route progress still changes the target
index and resets the worker. Baseline fallback retains its normal guidance law.

The focused adapter suites passed 12 navigation and 14 existing directional MPC
strategy tests in a network-disabled container. Regressions cover sticky datum
rejection, loss-of-input reset, replacement route, measured envelope rejection
with an otherwise fresh result, fixed direction targets and explicit point
course. These checks supplement the 50 solver/package tests above.

## Balanced payload cruise cost (2026-12-07)

`NavigationConfig.navigation_cruise_speed_weight` is an optional finite,
nonnegative weight (default zero). Positive values replace only the normalized
speed element of the legacy trim cost with `weight*(speed_cmd-goal_speed)^2`,
using a 1 m/s reference scale. Course/altitude trim, slew costs, bounds, model,
warm start and hard exclusion constraints are unchanged. The goal speed remains
an input from the route. No OptiTraj API was modified.

Regression tests evaluate the actual symbolic objective at custom route speeds,
check exact zero-weight compatibility, reject negative/nonfinite/boolean weights,
and reconstruct real solved objectives in the workspace study suite. The
workspace `docs/mpc-navigation-study.md` records image and flight results,
including failed checks. The simulation study resolves independent distance and
angle references into existing range and boresight weights; they are not new
physical FOV/range limits.


## Reduced navigation NLP (2026-12-07)

Opt-in `navigation_reduce_heading_state=True` substitutes the measured heading
minus course parameter into every prediction point. The public eight-state
interface and solution traces remain intact. `navigation_control_blocks` accepts
a comma-separated list of positive lengths summing to the horizon. Empty text
retains the previous independent controls. The study uses `1,1,2,3,4,4`.

The adapter compresses the NLP variables and omits only the now-identically-zero
heading equalities. It expands the solver result, then runs the original full
bounds and constraint checks. Pole constraints and inter-knot padding are not
removed. Shifted warm-start controls are projected onto their blocks before RK4
rollout. No OptiTraj files/API changed. The fixed-heading change is algebraically
equivalent; blocking reduces freedom and can change the chosen trajectory.

Tests cover equivalent objective values without blocking, refreshed nonzero
heading offsets, warm-start dynamics and repeated blocked controls, invalid
configuration, and rejection of an initial pole intersection. The first pole
fixture inherited a target offset, so did not actually intersect the pole; it
was corrected to explicit zero offsets. Failed evidence is retained in the root
`.mide-sitl/mpc/simplified-navigation/checks/controller.log`.


## Range-time pass and conservative projection correction — 2026-12-07

Added opt-in range-occupancy reward and a route-progress condition that ends
payload pursuit after passing the range window. Both default off/zero. The
course/altitude/airspeed interface, solver result validation, warm start and
worker lifetime remain. The study uses the existing command-reference cost to
discourage a post-pass turn while leaving speed free within 20–30 m/s.

Replaced separate horizontal/vertical forecast minima with distance to a capsule
enclosing the finite pole. It evaluates both coordinates at the same time.
The optional guard-aware problem also checks swept prediction segments, with a
continuous-model acceleration/chord bound plus 1 mm, instead of speed-based knot
padding. The bound is not an aircraft-model-error or integration-error guarantee.
Other profiles retain their existing path constraints. The independent simulator
guard is unchanged. The capsule is conservative above the pole's flat cap.

Regression evidence includes a recorded previously infeasible overflight that
now solves and a later descending request that must still be rejected because
its initial capsule projection intersects the envelope. This latter failure
motivated the 67 m route test; no collision threshold was relaxed. Flight results
are in the root navigation study. The source suite now has 73 passing tests;
the final CMake run has 78 passing tests with zero errors/failures/skips,
including the recorded-descent regression. The root study suite has 231 passing tests. No OptiTraj API change.
Audit method: code inspection and automated checks, not independent review.

## Optional horizontal wind compensation

Startup-only `navigation_wind_compensation` (ROS `mpc_` prefix) defaults to false.
It requires bank-lag navigation and finite-pole guard projection. The adapter
estimates wind as measured horizontal ENU ground velocity minus horizontal
true-airspeed velocity along measured yaw; horizontal airspeed is
`sqrt(TAS^2 - measured_climb^2)`. This assumes zero vertical wind and sideslip.
It consumes normal vehicle telemetry, never simulator truth. Sensor bias, time
skew, vertical wind and sideslip can bias this instantaneous estimate.

State `psi` remains ground course. For along-course wind `w_parallel` and crosswind
`w_perp`, ground speed is `w_parallel + sqrt(Va_horizontal^2 - w_perp^2)`.
Air heading is the direction of ground velocity minus wind. The bank response
uses course-command error. Course rate includes both the coordinated air turn
and the ground-course change caused by airspeed/climb acceleration in crosswind.
Payload heading uses air heading plus the residual heading-offset state.
Ground velocity also feeds the existing two-second pole projection.

Two constant states, `wind_east` and `wind_north` (m/s, air moves TO), are appended
to the request and trace. They are eliminated from the internal NLP at every
knot, retaining the previous decision-variable count. Warm-start rollouts use the
new estimate. `heading_offset` is zero from this estimator; historical traces
retain its original yaw-minus-course meaning. Objective reconstruction reads the
flag (missing means false) before selecting the state layout.

Reject nonfinite or excessive wind estimates. The norm must be at most
`minimum_speed*cos(max_pitch)-5`, ensuring at least 5 m/s forward ground speed
at every modeled course and speed/climb bound. This is a model validity limit,
not evidence of physical wind capability. The estimator is refreshed per solve
and held over the horizon; gust prediction, filtering and an EKF wind input are
not implemented. All command, freshness and independent simulation-stop gates
remain unchanged. See the root wind-model audit and flight comparison.

## Moving virtual target (2026-12-08)

Opt-in moving target requires the wind-aware model and spherical exclusion.
Position and constant velocity are appended to the prediction state and eliminated
analytically in the reduced solve. Midpoint objectives sample both moving payload
and target; collision projection uses relative velocity. Historical static paths
retain their behavior. Five moving-model tests and both objective reconstruction
modes pass. No OptiTraj API change. Flight validation remains separate.

Moving confirmation recorded one infeasible initial relative-motion forecast.
The result was rejected, held commands retained age, and the flight recovered.
Fixture navigation-moving-rejection.json and the six-test moving suite verify
rejection/reset and later recovery. The first diagnostic-label assertion expected
the worker label instead of the direct controller label; corrected without runtime
changes. Two complete pairs show a range/view tradeoff, not sustained following.

## Moving-target speed matching (2026-12-08)

Added optional `navigation_relative_velocity_weight`, finite/nonnegative and
startup-only through guidance. Positive weights require moving-target mode.
The stage term uses predicted ground velocity (including wind) minus the
constant-velocity target, all three ENU components, divided by (1 m/s)^2.
It adds no decision variables or constraints. Weight zero preserves prior
objectives. Cruise and route preferences remain independent and may compete.

Checks: squared error, wind compensation, vertical/lateral components, heading
wrap, invalid/static configurations, and reduced predicted closing speed. Root
study reconstructs the contribution independently from saved traces. The root
study report records flight evidence and limitations; no improvement is assumed.

## Target-relative viewpoint cost (2026-12-08)

Added optional following-position cost (squared payload-origin ENU distance
from a viewpoint oriented with target motion) and a command-speed reserve that
only tightens control bounds. Static/default weights and state/freshness/authority
bounds are unchanged. Zero target horizontal speed uses route course. The
reference is a nominal level-body viewing position; actual boresight still needs
truth measurement. Wind/nose geometry and independent trace reconstruction are
tested. No OptiTraj API changes. Root report contains all tuning and flight evidence.

## 2026-12-08 independent altitude-reference weight

Moving-target tests showed that the shared course/altitude weight suppressed
lateral correction when raised to stabilize altitude commands. Added optional
`navigation_altitude_control_weight`, default zero for historical compatibility.
A positive value replaces the altitude part only; course, speed, and slew costs
retain their existing definitions. It is finite, nonnegative and startup-only.
Regression checks cover replacement without double counting, unchanged course
cost, historical zero, invalid values, forwarding, read-only parameters, and
independent trace reconstruction. Flight verification is recorded in the root
MPC navigation study. OptiTraj and aircraft dynamics remain unchanged.


## Wind-aware viewpoint audit — 2026-12-10

The historical following-position reference assumes level flight along target
motion. New opt-in `navigation_follow_frame=payload_attitude` uses the full
predicted payload direction, with physical mount translation kept separate from
optical pitch correction. It adds no optimization variables or constraints.
`target_track` remains the default, including old trace reconstruction.

Draft checks: five geometry/configuration tests passed; 103 existing controller
tests passed; 11 objective-reconstruction tests passed. The first draft test
failed because the temporary package lacked `models`; the complete draft copy
resolved this test setup issue. The second caught the base numeric validator
rejecting the new string setting. The explicit exclusion plus enum validation
fix is covered by default/invalid-value tests. All failed logs remain under the
root `.mide-sitl/mpc/wind-view-validation/`. No OptiTraj API or source changes.

Integration and flight results are recorded in the root navigation study and
integration audit. Passing geometry tests does not establish wind performance.

Post-flight audit: the rebuilt image passed 108 controller tests, 217 stack tests
including isolated ROS checks, and 117 CMake tests (overlapping suites). The
root study suite passed 294 tests after adding failure-record exclusion coverage.
Six focused controller tests passed, including an exact captured input whose
initial proximity forecast was infeasible; rejection clears the warm start.
The fixture is `ros_mpc/tests/fixtures/navigation-wind-head60-rejection.json`.
All reported checks had zero skips.

Eight 40-second flights had valid records. Crosswind viewing was 3.433 s with
the new frame versus 3.400 s with the existing frame: one sample, not a proven
gain. Both headwind MPC flights had zero viewing time. A longer existing-frame
headwind diagnostic stopped on a 3.99818 m projected center separation against
the unchanged 4 m exclusion. Actual separation at the stop was 7.88096 m. Two
solver calls rejected infeasible inputs. The incomplete flight is excluded; the
prepared longer new-frame pair was not flown. These regression tests preserve
rejection and reporting behavior; they do not fix the aircraft response mismatch.
No limits or deadlines were relaxed. Runtime tested revision is de2e19b;
post-flight changes are tests, captured fixtures and documentation only.
