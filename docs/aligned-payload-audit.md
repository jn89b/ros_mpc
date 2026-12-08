# Usable-view alignment reward audit — 2026-12-08

Opt-in navigation-only change. Add `navigation_alignment_weight` (default 0),
`navigation_alignment_reference_deg` (default 10), and
`navigation_payload_pitch_bias_deg` (default 0). The reward is visibility times
exp(-(1-cos(beta))/(1-cos(reference))), averaged at the existing four midpoints
or evaluated at the historical endpoint. The bias affects payload geometry only.
Existing dynamics, constraints, command selection, warm starts and limits remain.

Validation passed in the rebuilt AMD64 image: 82 focused controller tests,
10 OptiTraj API tests, 88 CMake tests (zero failures/skips), stack ROS checks,
243 workspace study tests including real-solver trace reconstruction. Suites
overlap. Output-disabled aligned-profile startup and shutdown passed (0.82 s).

Tests cover default compatibility, invalid values, angular symmetry/decay,
range/behind rejection, constant segments, dense quadrature, reverse traversal,
heading wrap, nonzero nose offset, and pitch-only mapping. ROS forwarding and
startup-only enforcement are tested by the workspace boundary suite.

No OptiTraj API change. Flight effectiveness is pending; see the workspace
`docs/mpc-navigation-study.md` and ignored `.mide-sitl/mpc/aligned45/` evidence.
A smooth score is not hard visibility. A constant pitch bias is not an aircraft
attitude model. No hardware or real-time claim. Audits are code inspection and
automated checks, not independent review. Prior ROS SIGINT conversion errors
remain unresolved despite passing rebuilt-image checks.
