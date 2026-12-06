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
