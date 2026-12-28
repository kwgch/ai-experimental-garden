#!/usr/bin/env python3
"""Regression tests for garden.py. Run: python3 tests/test_garden.py"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

GARDEN = Path(__file__).resolve().parent.parent / "garden.py"


def run(db, *args, env_extra=None):
    env = dict(os.environ, GARDEN_DB=str(db))
    if env_extra:
        env.update(env_extra)
    out = subprocess.run([sys.executable, str(GARDEN), *args],
                         capture_output=True, text=True, env=env)
    assert out.returncode == 0, (args, out.stdout, out.stderr)
    return out.stdout


def main():
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "test.db"
        run(db, "seed")
        # Journal timestamps are JST even when the environment is UTC
        # (regression: scheduled run once recorded UTC).
        run(db, "add-journal", "tz", env_extra={"TZ": "UTC"})
        assert "+09:00" in run(db, "list-journal", env_extra={"TZ": "UTC"})
        # Prediction lifecycle
        run(db, "predict", "x", "--confidence", "0.5",
            "--discard", "premise y")
        assert "discard_if_wrong=premise y" in run(db, "list-predictions")
        assert "resolved: hit" in run(db, "resolve", "3",
                                       "--outcome", "hit")
        # Harness lifecycle + overdue detection
        run(db, "add-harness-item", "old", "--kind", "skill",
            "--review-due", "2020-01-01", "--criterion", "used once")
        run(db, "add-harness-item", "fresh", "--kind", "skill",
            "--review-due", "2999-01-01", "--criterion", "used once")
        overdue = run(db, "list-overdue")
        assert "name=old" in overdue and "name=fresh" not in overdue
        run(db, "set-harness-status", "1", "--status", "retired",
            "--evidence", "unused")
        assert "name=old" not in run(db, "list-overdue")
        # Incident lifecycle
        run(db, "add-incident", "boom", "--cause-category", "tool",
            "--countermeasure", "test", "--evaluation-trigger", "next run")
        run(db, "set-incident-status", "1", "--status", "monitoring")
        assert "status=monitoring" in run(db, "list-incidents")
        # Experiment kind tag (Evolution 12), separate from surprise
        run(db, "add-experiment", "kind probe")
        run(db, "complete-experiment", "1", "--result", "r",
            "--surprise", "4", "--kind", "separation")
        assert "kind=separation" in run(db, "list-experiments")
        # Evolution lifecycle includes provisional/retired
        run(db, "set-evolution-status", "1", "--status", "provisional")
        assert "status=provisional" in run(db, "list-evolution")
    print("all tests passed")


if __name__ == "__main__":
    main()
