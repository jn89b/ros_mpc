import time
import json
import tempfile
from pathlib import Path
import unittest
from unittest.mock import Mock, patch
from ros_mpc.worker import SolverWorker, WorkerSettings


class FakeController:
    def __init__(self, config):
        self.config = config
        self.reset_count = 0

    def reset(self):
        self.reset_count += 1

    def solve(self, state, target, control):
        time.sleep(self.config.get("delay", 0) if self.reset_count == 1 else 0)
        if self.config.get("fail"):
            raise ValueError("injected solver failure")
        return {
            "solution": {},
            "reset_count": self.reset_count,
            "solver_status": "Solve_Succeeded",
            "solve_latency_s": 0.001,
        }


def broken_factory(config):
    raise RuntimeError("missing solver backend")


class WorkerTests(unittest.TestCase):
    def wait(self, worker, predicate):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            worker.poll()
            if predicate():
                return
            time.sleep(0.001)
        self.fail("worker did not reach expected state: " + str(worker.last_error))

    def worker(self, config=None, factory=FakeController):
        worker = SolverWorker(config or {}, factory=factory)
        self.addCleanup(worker.close)
        self.wait(worker, lambda: worker.ready or worker.solver_status == "fatal")
        return worker

    def test_child_seed_reset_on_generation_key_and_expired_result(self):
        worker = self.worker()
        def request(key, now=None):
            self.assertTrue(worker.submit((0,)*7, (0,)*7, (0,)*4, key, now))
            self.wait(worker, lambda: not worker.busy)
            self.assertIsNotNone(worker.last_result)
            return worker.last_result["reset_count"]
        self.assertEqual(request(("route", 0)), 1)
        # Use synthetic submission times only to bypass rate spacing; poll still
        # uses the real clock and the already completed result remains fresh.
        now = worker.last_submission_s + 1/30
        self.assertEqual(request(("route", 0), now), 1)
        self.assertEqual(request(("route", 1), now + 1/30), 2)
        worker.reset()
        self.assertEqual(request(("route", 1)), 3)
        self.assertEqual(request(("route", 1), worker.last_submission_s+.06), 4)

    def test_one_inflight_success_and_reset(self):
        worker = self.worker({"delay": 0.01})
        self.assertTrue(worker.submit((0,) * 7, (0,) * 7, (0,) * 4, ("route", 0)))
        self.assertFalse(worker.submit((1,) * 7, (0,) * 7, (0,) * 4, ("route", 0)))
        self.wait(worker, lambda: not worker.busy)
        self.assertIsNotNone(worker.last_result)
        worker.reset()
        self.assertIsNone(worker.last_result)

    def test_inflight_result_after_reset_is_rejected(self):
        worker = self.worker({"delay": 0.01})
        worker.submit((0,) * 7, (0,) * 7, (0,) * 4, ("old", 0))
        worker.reset()
        self.wait(worker, lambda: not worker.busy)
        self.assertIsNone(worker.last_result)
        self.assertEqual(worker.last_error, "superseded result")
        self.assertTrue(worker.submit((0,)*7, (0,)*7, (0,)*4, ("new", 0)))
        self.wait(worker, lambda: not worker.busy)
        self.assertEqual(worker.last_result["reset_count"], 2)

    def test_timeout_counted_once(self):
        worker = self.worker({"delay": 0.09})
        worker.submit((0,) * 7, (0,) * 7, (0,) * 4, ("route", 0))
        self.wait(worker, lambda: not worker.busy)
        self.assertIsNone(worker.last_result)
        self.assertEqual(worker.deadline_misses, 1)
        self.assertEqual(worker.consecutive_failures, 1)
        self.assertTrue(worker.submit((0,)*7, (0,)*7, (0,)*4, ("route", 0)))
        self.wait(worker, lambda: not worker.busy)
        self.assertEqual(worker.last_result["reset_count"], 2)

    def test_exception_is_visible(self):
        worker = self.worker({"fail": True})
        worker.submit((0,) * 7, (0,) * 7, (0,) * 4, ("route", 0))
        self.wait(worker, lambda: not worker.busy)
        self.assertIn("injected solver failure", worker.last_error)
        self.assertEqual(worker.consecutive_failures, 1)

    def test_missing_backend_and_bounded_shutdown(self):
        worker = self.worker(factory=broken_factory)
        self.assertIn("missing solver backend", worker.last_error)
        hung = self.worker({"delay": 10})
        hung.submit((0,) * 7, (0,) * 7, (0,) * 4, ("route", 0))
        start = time.monotonic()
        hung.close()
        self.assertLess(time.monotonic() - start, 2)
        self.assertFalse(hung._process.is_alive())
        hung.close()

    def test_trace_records_inputs_and_failures(self):
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory)/"solver.jsonl"
            worker = SolverWorker({"fail": True}, WorkerSettings(trace_path=str(trace)), factory=FakeController)
            try:
                self.wait(worker, lambda: worker.ready)
                worker.submit((1,)*7, (2,)*7, (3,)*4, ("route", 0))
                self.wait(worker, lambda: not worker.busy)
            finally:
                worker.close()
            rows = [json.loads(line) for line in trace.read_text().splitlines()]
            self.assertEqual(rows[0]['config'], {"fail":True})
            self.assertEqual(rows[1]['request']['state'], [1]*7)
            self.assertIn('injected solver failure', rows[1]['error'])
            self.assertGreaterEqual(rows[1]['completed_s'], rows[1]['request']['submitted_s'])

    def test_invalid_timing_rejected(self):
        for args in (
            {"solve_rate_hz": 10},
            {"deadline_s": 0.500001},
            {"deadline_s": 0},
            {"deadline_s": -0.01},
            {"deadline_s": float("inf")},
            {"deadline_s": float("nan")},
        ):
            with self.assertRaises(ValueError):
                WorkerSettings(**args)

    def test_opt_in_100ms_accepts_75ms_result_and_rejects_later_timeout(self):
        self.assertEqual(WorkerSettings().deadline_s, .05)
        with patch('ros_mpc.worker.mp.get_context') as context:
            connection, child = Mock(), Mock()
            context.return_value.Pipe.return_value = connection, child
            connection.poll.return_value = False
            worker = SolverWorker({}, WorkerSettings(deadline_s=.1))
            self.addCleanup(worker.close)
            worker.ready = True
            worker.submit((0,)*7, (0,)*7, (0,)*4, ('route',0), 10.)
            request = connection.send.call_args.args[0]
            connection.poll.side_effect = [True, False]
            connection.recv.return_value = dict(kind='result', request=request,
                completed_s=10.06, error=None, solver_status='Solve_Succeeded')
            worker.poll(10.075)
            self.assertIsNotNone(worker.last_result)
            self.assertIsNone(worker.last_error)
            self.assertEqual(worker.deadline_misses, 0)
            connection.poll.side_effect = None
            worker.submit((0,)*7, (0,)*7, (0,)*4, ('route',0), 10.08)
            worker.poll(10.181)
            self.assertEqual(worker.last_error, 'deadline exceeded')
            worker.poll(10.182)
            self.assertEqual(worker.deadline_misses, 1)

    def test_opt_in_200ms_accepts_175ms_result_and_rejects_later_timeout(self):
        self.assertEqual(WorkerSettings().deadline_s, .05)
        with patch('ros_mpc.worker.mp.get_context') as context:
            connection, child = Mock(), Mock()
            context.return_value.Pipe.return_value = connection, child
            connection.poll.return_value = False
            worker = SolverWorker({}, WorkerSettings(deadline_s=.2))
            self.addCleanup(worker.close)
            worker.ready = True
            worker.submit((0,)*7, (0,)*7, (0,)*4, ('route',0), 10.)
            request = connection.send.call_args.args[0]
            connection.poll.side_effect = [True, False]
            connection.recv.return_value = dict(kind='result', request=request,
                completed_s=10.16, error=None, solver_status='Solve_Succeeded')
            worker.poll(10.175)
            self.assertIsNotNone(worker.last_result)
            self.assertIsNone(worker.last_error)
            self.assertEqual(worker.deadline_misses, 0)
            connection.poll.side_effect = None
            worker.submit((0,)*7, (0,)*7, (0,)*4, ('route',0), 10.18)
            worker.poll(10.381)
            self.assertEqual(worker.last_error, 'deadline exceeded')
            worker.poll(10.382)
            self.assertEqual(worker.deadline_misses, 1)

    def test_opt_in_500ms_accepts_350ms_and_rejects_late_result(self):
        self.assertEqual(WorkerSettings().deadline_s, .05)
        with patch('ros_mpc.worker.mp.get_context') as context:
            connection, child = Mock(), Mock()
            context.return_value.Pipe.return_value = connection, child
            connection.poll.return_value = False
            worker = SolverWorker({}, WorkerSettings(deadline_s=.5))
            self.addCleanup(worker.close)
            worker.ready = True
            worker.submit((0,)*7, (0,)*7, (0,)*4, ('route',0), 10.)
            request = connection.send.call_args.args[0]
            connection.poll.side_effect = [True, False]
            connection.recv.return_value = dict(kind='result', request=request,
                completed_s=10.3, error=None, solver_status='Solve_Succeeded')
            worker.poll(10.35)
            self.assertEqual(worker.last_result['request']['submitted_s'], 10.)
            connection.poll.side_effect = None
            worker.submit((0,)*7, (0,)*7, (0,)*4, ('route',0), 10.4)
            late_request = connection.send.call_args.args[0]
            connection.poll.side_effect = [True, False]
            connection.recv.return_value = dict(kind='result', request=late_request,
                completed_s=10.91, error=None, solver_status='Solve_Succeeded')
            worker.poll(10.92)
            self.assertEqual(worker.last_error, 'deadline exceeded')
            self.assertEqual(worker.last_result['request']['submitted_s'], 10.)
            self.assertEqual(worker.deadline_misses, 1)

    def test_submillisecond_timer_jitter_does_not_skip_period(self):
        worker = self.worker()
        start = time.monotonic()
        worker.submit((0,) * 7, (0,) * 7, (0,) * 4, ("route", 0), start)
        self.wait(worker, lambda: not worker.busy)
        self.assertFalse(
            worker.submit((0,) * 7, (0,) * 7, (0,) * 4, ("route", 0), start + 0.01)
        )
        self.assertTrue(
            worker.submit(
                (0,) * 7, (0,) * 7, (0,) * 4, ("route", 0), start + 1 / 30 - 0.0001
            )
        )
