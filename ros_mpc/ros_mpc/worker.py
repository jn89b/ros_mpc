"""One persistent spawned solver process; no ROS or solver import in the parent.

Only one small request is in flight. Busy ticks retain inputs in the caller,
so no stale request backlog can build up. Generation tags invalidate resets.
"""

from dataclasses import dataclass
import multiprocessing as mp
import signal
from time import monotonic


def _controller_factory(config):
    from .directional import DirectionalConfig, DirectionalController

    config = dict(config)
    kind = config.pop("controller_kind", "directional")
    if kind == "navigation":
        from .navigation import NavigationConfig, NavigationController
        return NavigationController(NavigationConfig(**config))
    if kind != "directional":
        raise ValueError("controller_kind must be directional or navigation")
    return DirectionalController(DirectionalConfig(**config))


def _serve(connection, config, factory, trace_path=""):
    # The owning node closes/terminates this process. Avoid a second Ctrl-C
    # interrupting IPC or native solver cleanup during ROS launch shutdown.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    trace = None
    try:
        if trace_path:
            import json
            trace = open(trace_path, 'a', buffering=1)
            trace.write(json.dumps({'kind':'configuration','config':config})+'\n')
        start = monotonic()
        controller = factory(config)
        connection.send({"kind": "ready", "initialization_s": monotonic() - start})
        previous_key = None
        while True:
            request = connection.recv()
            if request is None:
                return
            try:
                key = (request["generation"], request["key"])
                if key != previous_key or not request["reuse_solution"]:
                    controller.reset()
                previous_key = key
                result = controller.solve(
                    request["state"], request["target"], request["control"]
                )
                response = {**result, "error": None}
            except Exception as exc:
                response = {"error": str(exc), "solver_status": type(exc).__name__}
            message = {**response, "kind": "result", "request": request,
                       "completed_s": monotonic()}
            connection.send(message)
            if trace is not None:
                # Optional experiment recording happens after handoff, outside
                # ROS callbacks. IO can still affect subsequent request latency.
                trace.write(json.dumps(message, default=lambda value: value.tolist())+'\n')
    except (EOFError, BrokenPipeError):
        pass
    except Exception as exc:
        connection.send({"kind": "fatal", "error": str(exc)})
    finally:
        if trace is not None:
            trace.close()
        connection.close()


@dataclass(frozen=True)
class WorkerSettings:
    solve_rate_hz: float = 30.0
    deadline_s: float = 0.05
    trace_path: str = ""

    def __post_init__(self):
        from math import isfinite

        if not isfinite(self.solve_rate_hz) or not 20 <= self.solve_rate_hz <= 30:
            raise ValueError("MPC solve rate must be 20–30 Hz")
        if not isfinite(self.deadline_s) or not 0 < self.deadline_s <= 0.5:
            raise ValueError("MPC deadline must be in (0, 0.5] seconds")


class SolverWorker:
    def __init__(
        self, config, settings=WorkerSettings(), *, factory=_controller_factory
    ):
        self.settings = settings
        context = mp.get_context("spawn")
        self._connection, child = context.Pipe()
        self._process = context.Process(
            target=_serve, args=(child, config, factory, settings.trace_path), daemon=True
        )
        self._process.start()
        child.close()
        self.generation = 0
        self.ready = False
        self.busy = False
        self.closed = False
        self.last_submission_s = float("-inf")
        self.last_result = None
        self.last_error = "initializing"
        self.deadline_misses = 0
        self.consecutive_failures = 0
        self.initialization_s = None
        self.solve_latency_s = None
        self.solver_status = "initializing"
        self.completed_solves = 0
        self.failed_solves = 0
        self.last_completion_latency_s = None
        self._inflight = None
        self._timeout_counted = False

    def reset(self):
        self.generation += 1
        self.last_result = None
        self.last_submission_s = float("-inf")
        self.last_error = "reset"

    def poll(self, now_s=None):
        now_s = monotonic() if now_s is None else now_s
        if self.closed:
            return
        if (
            self.busy
            and not self._timeout_counted
            and now_s - self._inflight["submitted_s"] > self.settings.deadline_s
        ):
            self.deadline_misses += 1
            self.consecutive_failures += 1
            self.last_error = "deadline exceeded"
            self._timeout_counted = True
        try:
            while self._connection.poll():
                message = self._connection.recv()
                if message["kind"] == "ready":
                    self.ready = True
                    self.initialization_s = message["initialization_s"]
                    self.solver_status = "ready"
                    self.last_error = "waiting for first solution"
                elif message["kind"] == "fatal":
                    self.ready = False
                    self.last_error = "worker initialization: " + message["error"]
                    self.solver_status = "fatal"
                else:
                    self.busy = False
                    request = message["request"]
                    self.completed_solves += 1
                    self.failed_solves += int(message["error"] is not None)
                    self.last_completion_latency_s = (
                        message["completed_s"] - request["submitted_s"]
                    )
                    self.solver_status = message["solver_status"]
                    self.solve_latency_s = message.get("solve_latency_s")
                    if request["generation"] != self.generation:
                        self.last_error = "superseded result"
                    elif now_s - request["submitted_s"] > self.settings.deadline_s:
                        self.last_error = "deadline exceeded"
                        if not self._timeout_counted:
                            self.deadline_misses += 1
                            self.consecutive_failures += 1
                    elif message["error"]:
                        self.last_error = message["error"]
                        if not self._timeout_counted:
                            self.consecutive_failures += 1
                    else:
                        self.last_result = message
                        self.last_error = None
                        self.consecutive_failures = 0
        except (EOFError, OSError):
            self.ready = False
            self.busy = False
            if self.solver_status != "fatal":
                self.last_error = "worker exited"
        if not self._process.is_alive():
            self.ready = False
            self.busy = False
            self.last_error = self.last_error or "worker exited"

    def submit(self, state, target, control, key, now_s=None):
        now_s = monotonic() if now_s is None else now_s
        if (
            self.closed
            or not self.ready
            or self.busy
            # A sub-millisecond timer variation must not skip an entire
            # guidance tick when polling at an integer multiple of MPC Hz.
            or now_s - self.last_submission_s < 1 / self.settings.solve_rate_hz - 0.0005
        ):
            return False
        request = {
            "state": state,
            "target": target,
            "control": control,
            "key": key,
            "generation": self.generation,
            "submitted_s": now_s,
            # Reuse only a result accepted by the parent, still fresh now.
            "reuse_solution": bool(
                self.last_result is not None and self.last_error is None
                and now_s - self.last_result["request"]["submitted_s"]
                <= self.settings.deadline_s),
        }
        try:
            self._connection.send(request)
        except (BrokenPipeError, OSError):
            self.ready = False
            self.last_error = "worker exited"
            return False
        self.busy = True
        self._inflight = request
        self._timeout_counted = False
        self.last_submission_s = now_s
        return True

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            if self._process.is_alive() and not self.busy:
                self._connection.send(None)
        except (BrokenPipeError, OSError):
            pass
        self._process.join(timeout=0.2)
        if self._process.is_alive():
            self._process.terminate()
            self._process.join(timeout=0.5)
        if self._process.is_alive():
            self._process.kill()
            self._process.join(timeout=0.5)
        self._connection.close()
