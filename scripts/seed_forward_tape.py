"""Seed a frozen worktree's forward tape with evidence this freeze can own.

The scheduled runner checks out `main`, which owns the full append-only tape
(including rows from earlier, superseded experiments), then executes the
FROZEN commit in an isolated worktree. A current freeze's `run_step` refuses
a tape containing rows dated on or before `frozen_at_date`: those rows are
evidence of a rule that had not been sealed yet. Copying main's whole tape
into the frozen tree therefore aborts every real forward step, which is how
the v2 experiment stopped accruing days after the 2026-10-11 re-freeze.

This script writes the tape the frozen code is allowed to see: only rows
strictly after the freeze date. Main's own tape is never touched, and the
merge step preserves its historical rows byte-for-byte (the merge drops
pre-freeze rows only from INCOMING evidence).

Usage (from the repo root, on main):
    python scripts/seed_forward_tape.py \
        --freeze freeze.json \
        --log forward_log.jsonl \
        --out "$FROZEN_TREE/forward_log.jsonl"
"""
from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path
from typing import Any


def frozen_at(freeze_path: str | Path) -> str:
    """Return the freeze's `frozen_at_date`, failing closed on bad input."""
    try:
        manifest = json.loads(Path(freeze_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read freeze manifest {freeze_path}: {exc}") from exc
    value = manifest.get("frozen_at_date")
    if not isinstance(value, str):
        raise ValueError(f"freeze manifest has no valid frozen_at_date ({value!r})")
    try:
        date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"freeze manifest has an invalid frozen_at_date ({value!r})") from exc
    return value


def seed_rows(rows: list[dict[str, Any]], cutoff: str) -> list[dict[str, Any]]:
    """Keep only rows strictly after `cutoff`, preserving their order.

    Rows at or before the cutoff belong to an earlier experiment; admitting
    them to a new experiment's tape would let old evidence read as forward
    evidence. Validation is deliberately strict so a malformed tape cannot be
    silently laundered into a clean one.
    """
    kept: list[dict[str, Any]] = []
    previous: str | None = None
    for i, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            raise ValueError(f"forward log row {i} is not an object")
        day = row.get("date")
        if not isinstance(day, str):
            raise ValueError(f"forward log row {i} has no date")
        try:
            date.fromisoformat(day)
        except ValueError as exc:
            raise ValueError(f"forward log row {i} has an invalid date ({day!r})") from exc
        if previous is not None and day <= previous:
            raise ValueError(f"forward log dates are not strictly increasing at row {i}")
        previous = day
        if day > cutoff:
            kept.append(row)
    return kept


def read_rows(path: str | Path) -> list[dict[str, Any]]:
    """Read a JSONL tape. A missing file is an empty tape, not an error."""
    p = Path(path)
    if not p.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line_no, raw in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"forward log JSON is corrupt at line {line_no}: {exc}") from exc
        rows.append(row)
    return rows


def write_rows(path: str | Path, rows: list[dict[str, Any]]) -> None:
    """Write a deterministic JSONL tape (one compact object per line)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in rows),
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", default="freeze.json", help="freeze manifest on main")
    parser.add_argument("--log", default="forward_log.jsonl", help="main's full append-only tape")
    parser.add_argument("--out", required=True, help="destination tape inside the frozen worktree")
    args = parser.parse_args(argv)

    try:
        cutoff = frozen_at(args.freeze)
        all_rows = read_rows(args.log)
        seeded = seed_rows(all_rows, cutoff)
        write_rows(args.out, seeded)
    except ValueError as exc:
        print(f"::error::{exc}")
        return 1

    dropped = len(all_rows) - len(seeded)
    print(
        f"seeded {len(seeded)} post-freeze row(s) into the frozen tape; "
        f"excluded {dropped} row(s) dated on/before {cutoff}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
