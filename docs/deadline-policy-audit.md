# Optional 100 ms result-age policy

2026-12-06 (America/Chicago). The user authorized a 100 ms deadline for the
Tiguar payload study. `WorkerSettings.deadline_s` now accepts `(0, 0.1]` seconds;
its default remains 0.05 seconds. Rate bounds and all worker checks are unchanged.
The study selects 0.1 explicitly in a new run directory. Original request times
remain intact; this is not a reset of command age. The 40 ms solve budget remains
unchanged for the first comparison, to isolate the result-age policy.

This is an experiment policy change, not an OptiTraj API defect or proof of
real-time operation. Initial 50 ms flights remain separate evidence. A new worker
regression checks acceptance at 75 ms, rejection after 100 ms and one timeout
count per request. Invalid timing tests reject zero, nonfinite and >100 ms values.
The root analyzer records the chosen threshold and retains explicit 50 ms
reference counts. Repeated sends retain original solution age.

Validation and image identity: see the root `docs/mpc-range-sweep.md` 10 m study
and `.mide-sitl/mpc/mpc-only-10m-20261206/validation/`. Validation passed: root `scripts/check_mpc.sh --build` for `mide-mpc:attitude-bounds`: 207 API/controller/stack tests and 45 registered package checks; 139 root study tests. No skips. Both 50 ms/default-fallback and 100 ms/MPC-only output-disabled startup and shutdown checks passed. Raw evidence is also under `.mide-sitl/mpc/mpc-attitude-bounds-20261206/validation/`.


## Explicit 200 ms experiment policy

The user subsequently authorized overriding the 100 ms limit for the Tiguar
simulation experiment. `WorkerSettings.deadline_s` accepts `(0, 0.2]` seconds;
the default stays 0.05 s and selecting 0.1 s retains its existing behavior.
This expands only the startup policy boundary. Worker freshness remains relative
to the original submission time, with unchanged generation reset, one request in
flight, failure propagation and deadline counting. Solver/model/objective and
OptiTraj code are unchanged. A 200 ms policy is not evidence of real-time
operation or permission to use a result after its selected deadline.

Boundary regressions reject values greater than 0.2, zero, negative, infinity and
NaN. A new worker test accepts a result aged 175 ms only under explicit 200 ms
settings, then rejects the next request after 200 ms and counts its timeout once.
The earlier 100 ms regression remains in place. No flight was started for this
policy change; simulation execution is handled separately by the authorized
experiment harness.

Validation: all 11 focused `test_mpc_worker.py` tests passed against mounted
source in the existing image
`sha256:d2ffb083d9c2ed417206c7f1494ecc2881ddfe977bf1d49113180642e3c548b8`
with networking disabled. `git diff --check` passed. This tests worker policy,
not a rebuilt runtime image or vehicle command acceptance.
