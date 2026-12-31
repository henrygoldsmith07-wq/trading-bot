#!/usr/bin/env python3
"""Recurring miss-class checks for trading-bot.

One command that proves the mistakes this repo has already shipped a fix for
have not come back. Run it before opening a PR and read the PASS/FAIL lines.

Miss classes and the check that catches each one:
1. derived doc drifts from the evidence  -> README canonical block (--check)
2. a merge rewrites committed history    -> legacy v1 rows keep their known corruption and no v2 stamp
3. the runner flags its own healthy rows -> the gap-session intent_ts test (tests/test_prospective.py)
4. assumptions pinned to tape size       -> forward dates strictly increasing, no duplicate date
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bot.lifecycle import lifecycle_problems  # noqa: E402

FORWARD_LOG = ROOT / "forward_log.jsonl"


def _rows() -> list[dict]:
    text = FORWARD_LOG.read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def check_readme_canonical() -> list[str]:
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "derive_canonical_readme.py"), "--check"],
        capture_output=True, text=True, cwd=ROOT,
    )
    if proc.returncode == 0:
        return []
    return [(proc.stdout + proc.stderr).strip() or f"exit {proc.returncode}"]


def check_legacy_history_preserved(rows: list[dict]) -> list[str]:
    legacy = [r for r in rows if "experiment" not in r]
    if not legacy:
        return ["no legacy (unstamped) rows remain in the forward log"]
    if not any(lifecycle_problems(o, r.get("date")) for r in legacy for o in r.get("orders", []) or []):
        return ["the known legacy corruption is no longer visible - was history rewritten?"]
    return []


def check_runner_intent_on_gap() -> list[str]:
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "tests/test_prospective.py",
         "-k", "test_intent_ts_is_the_session_open_across_a_market_gap"],
        capture_output=True, text=True, cwd=ROOT,
    )
    if proc.returncode == 0:
        return []
    return [(proc.stdout + proc.stderr).strip()[-500:] or f"exit {proc.returncode}"]


def check_forward_dates(rows: list[dict]) -> list[str]:
    dates = [r.get("date") for r in rows]
    problems: list[str] = []
    if len(set(dates)) != len(dates):
        problems.append("duplicate forward date in the log")
    if dates != sorted(dates):
        problems.append("forward dates are not in increasing order")
    return problems


def main() -> int:
    rows = _rows()
    checks = [
        ("readme canonical block in sync", lambda: check_readme_canonical()),
        ("legacy v1 rows preserved verbatim", lambda: check_legacy_history_preserved(rows)),
        ("runner stamps honest intent_ts across a gap", lambda: check_runner_intent_on_gap()),
        ("forward dates strictly increasing, unique", lambda: check_forward_dates(rows)),
    ]
    failed = 0
    for name, fn in checks:
        problems = fn()
        if problems:
            failed += 1
            print(f"FAIL  {name}")
            for p in problems[:5]:
                print(f"      {p}")
        else:
            print(f"PASS  {name}")
    print(f"{len(checks) - failed}/{len(checks)} miss-class checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
