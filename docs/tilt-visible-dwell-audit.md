# Fixed tilted payload and joint viewing dwell

The opt-in navigation `navigation_dwell_mode="range_fov"` uses the existing
`camera.geometry` smooth visibility product (front, four side and two range
planes) for dwell. Historical `range` remains the default. Camera elevation -45°
means downward in the existing FLU/ENU convention. The nose offset is unchanged.
No OptiTraj API, solver dependency, aircraft model, collision constraint or
command gate changes are required.

`endpoint` evaluates the next knot. `midpoint4` averages four samples on the
payload-origin chord. Attitude angles interpolate along their shortest wrapped
arcs; aircraft position is recovered by subtracting the rotated nose offset so
geometry uses exactly the intended payload origin. This quadrature approximates
inter-knot visibility; it does not add dynamic prediction knots or guarantee
continuous visibility. Angle interpolation assumes the model's modest bank and
pitch limits. Hard metrics still use physical distance and actual frustum planes.
The smooth reward is a surrogate, not exact binary viewing time.

Validation and measured timing are tracked in the workspace report
`docs/mpc-navigation-study.md`, section Tilted-payload viewing study. Tests cover
downward sign, range/FOV discrimination, heading wrap, stationary/reversed
segments, offsets, trace reconstruction, startup forwarding and resume rejection.
