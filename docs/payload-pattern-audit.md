# Payload coverage patterns — 2026-12-10

`CameraConfig.coverage_pattern` defaults to `directional` (unchanged rectangular
frustum). `azimuth_omni` requires horizontal FOV 360 degrees and elevation zero;
vertical FOV stays strictly between 0 and 180 degrees. The requested experiment
uses a 60-degree vertical band around body vertical. Bank and pitch rotate it;
the 0.01 m nose translation remains physical. This is binary geometric coverage,
not a measured RF gain, polarization, occlusion or link-budget model.

For local payload displacement `(x,y,z)`, ring depth is
`sqrt(x*x+y*y+1e-8)`. Vertical margins are depth*tan(VFOV/2) ± z. Range limits
are unchanged. The epsilon keeps optimization derivatives finite; hard measured
coverage removes it. No forward/back or azimuth constraint applies to the ring.
The historical `boresight_error_deg` numerical slot represents absolute elevation
from the ring plane for this pattern; it is NOT forward boresight accuracy.
Study summaries label that definition explicitly. Horizontal error is not a ring
objective or acceptance metric.

The opt-in payload-attitude following cost becomes squared distance to the nearest
point on the desired-radius ring, preserving its existing weight. Ring following
rejects the target-track frame so the recorded frame cannot misdescribe behavior.
Range, cruise, relative velocity, tracking, slew, collision constraints, horizon,
solver budgets, reset/freshness behavior and command gates are unchanged. No
OptiTraj API changes. Traces include the configuration and independent objective
reconstruction includes the new pattern. Missing historical pattern is directional.

Focused tests cover all azimuths, back/axis rejection, vertical boundaries, attitude
and nose transforms, finite symbolic gradients, azimuth-neutral following cost,
invalid settings, directional compatibility and solved-trace reconstruction.
See the root integration audit for exact test/build/flight results. Flight
performance and repeatability remain to be measured on the frozen rebuilt image.
