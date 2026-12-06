# Payload objective audit

Base: 072ad0a. New modes are opt-in; legacy remains numerically unchanged.

- Correct additive stage weighting; normalized waypoint tracking (100 m).
- Penalize controls relative to level-flight attitude/requested speed, plus
  normalized control changes. First slew is measured-state-relative.
- Direct range squared and 1-cos(boresight), without a visibility gate.
- Soft 5–100 m range acquisition penalties; hard pole clearance unchanged.
- Retain unused yaw-input slot for API compatibility; regularize it toward zero.
- Report `in_range` independently from `in_view`.
- No OptiTraj changes or API fixes in this work.

Initial offline suite: 27 passed, no skips, using the existing MPC image with
new source mounted read-only. New tests include ordering/behind-target behavior,
finite derivatives outside FOV/at payload origin, equal stage weights, trim speed,
invalid parameters, real finite-pole solve and overlap rejection. Final image
checks and flight limits are recorded in root docs/mpc-range-boresight-study.md.

Final Docker checks: 7 OptiTraj + 27 MPC + 123 stack tests passed, no skips.
CMake reports 31 tests (overlapping wrappers, not extra unique tests). Installed
source hashes match. Image startup stayed output-disabled and shutdown took
0.617 s with launch exit 0. Test logs are in root ignored
`.mide-sitl/mpc/range-boresight-validation/`. These checks do not establish
flight performance or hard real-time timing. The legacy objective equivalence
test still passes unchanged.
