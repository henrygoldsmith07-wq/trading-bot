"""The recurring miss-class script must pass on the committed repository."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_recurring_miss_checks_pass():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "check_misses.py")],
        capture_output=True, text=True, cwd=ROOT,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "4/4 miss-class checks passed" in proc.stdout
