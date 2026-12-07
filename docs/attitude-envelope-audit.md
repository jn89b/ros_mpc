# Measured-attitude envelope audit

2026-12-06. Status: offline checks passed; updated SITL completed but failed flight-envelope acceptance.
The user requested updated bounds after the 0–10 m MPC-only pilot.

The payload trace rejected 177 measured states before optimization: 53 for roll,
21 for pitch, and 103 for local altitude. Recorded peaks were 48.49 degrees roll
and 17.74 degrees pitch, above the old 45/15 degree state envelope.

`DirectionalConfig.roll_state_margin_rad` and `pitch_state_margin_rad` now add
nonnegative margins to state bounds only. Both default to zero, preserving
existing configurations. The experiment explicitly selects 5 degrees each,
producing roll ±50 and pitch ±20 degrees. Optimizer controls stay roll ±45,
pitch ±10 degrees, and speed 20–30 m/s. State margins must remain finite and
keep the total envelope below 90 degrees. Measured-state rejection now names
the variable, value and allowed interval. Warm starts and residual checks stay.

This is a ros_mpc model/configuration change, not an OptiTraj API defect. No
OptiTraj code was changed. The model envelope permits a solve from measured
overshoot; it does not establish a physical safe aircraft envelope. The stack
still validates the selected predicted attitude against its command envelope.

Verification: `python3 /source/ros_mpc/scripts/check_mpc.py` inside the MPC image
passed 41 tests. A new real-solve regression reproduces both attitude peaks and
checks unchanged control bounds, rejects states beyond the new envelope, and
keeps altitude rejection. Invalid margin tests cover negative/nonfinite values
and the 90 degree singularity. Stack forwarding/read-only checks and study
manifest isolation also pass; root audit records all commands and image IDs.

Open finding: fixed local-altitude bounds do not follow the actual estimator
origin. The old 60 m route goal was at local z=-1.2924 m, so [-10,90] is not
exactly [50,150] relative-home. Altitude bounds and the independent 50 m safety
floor remain unchanged pending a datum-correct configuration fix. No widening
of clearance, speed, command TTL or authority gates accompanies these margins.

Pilot result: 20 s recorded; no roll-envelope rejections, but 154 altitude,
51 speed and 44 pitch rejections remained. Maximum pitch reached 26.08 degrees;
minimum airspeed was 18.626 m/s and relative-home altitude 44.467 m. Those values
remain outside their applicable limits. The low-speed sample was added to the
existing rejection regression (41 controller tests pass). The root analysis
now audits flight-envelope acceptance separately from process completion.
No further limits were widened and no accepted repeat set was claimed.
