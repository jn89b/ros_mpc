#!/usr/bin/env python3
"""Offline MPC tests only. Never discover the legacy Commander tests."""
import os
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        (
            str(root / "ros_mpc"),
            str(root.parent / "OptiTraj"),
            env.get("PYTHONPATH", ""),
        )
    )
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.call(
        [
            sys.executable,
            "-m",
            "unittest",
            "discover",
            "-s",
            str(root / "ros_mpc/tests"),
            "-p",
            "test_mpc_*.py",
            "-v",
        ],
        env=env,
    )


if __name__ == "__main__":
    raise SystemExit(main())
