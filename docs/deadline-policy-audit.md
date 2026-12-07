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
