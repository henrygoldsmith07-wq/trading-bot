"""The frozen runner must see only evidence its own freeze can own.

Regression for the v2 stall: the workflow used to copy main's whole append-only
tape into the frozen worktree. The frozen `run_step` rejects any row dated on
or before the freeze, so every real forward day aborted while legacy-schedule
no-op runs kept the workflow green. The fix is CI-harness-only -- `bot/*.py`
is unchanged, so an in-flight freeze is not invalidated by the repair.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from scripts.seed_forward_tape import frozen_at, main, read_rows, seed_rows, write_rows

CUTOFF = "2026-10-11"


def _row(day: str, ret: float = 0.001) -> dict:
    return {"date": day, "port_ret": ret, "assets": {"BTCUSDT": {"weight": 1.0}}}


def _freeze(tmp_path: Path, frozen: str = CUTOFF) -> Path:
    p = tmp_path / "freeze.json"
    p.write_text(json.dumps({"frozen_at_date": frozen}), encoding="utf-8")
    return p


def test_frozen_at_reads_manifest(tmp_path: Path) -> None:
    assert frozen_at(_freeze(tmp_path)) == CUTOFF


def test_frozen_at_rejects_missing_or_invalid(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="no valid frozen_at_date"):
        frozen_at(bad)
    bad.write_text('{"frozen_at_date": "not-a-date"}', encoding="utf-8")
    with pytest.raises(ValueError, match="invalid frozen_at_date"):
        frozen_at(bad)


def test_seed_rows_keeps_only_post_freeze_rows() -> None:
    rows = [
        _row("2026-10-09"),
        _row("2026-10-10"),
        _row("2026-10-11"),  # same day as freeze: not forward evidence
        _row("2026-10-12"),
        _row("2026-10-13"),
    ]
    result = seed_rows(rows, CUTOFF)
    assert [r["date"] for r in result] == ["2026-10-12", "2026-10-13"]


def test_seed_rows_fails_closed_on_malformed_tape() -> None:
    with pytest.raises(ValueError, match="not an object"):
        seed_rows([{"date": "2026-10-12"}, "bad"], CUTOFF)  # type: ignore[list-item]
    with pytest.raises(ValueError, match="no date"):
        seed_rows([{"port_ret": 0.1}], CUTOFF)
    with pytest.raises(ValueError, match="invalid date"):
        seed_rows([_row("oops")], CUTOFF)
    with pytest.raises(ValueError, match="strictly increasing"):
        seed_rows([_row("2026-10-13"), _row("2026-10-12")], CUTOFF)


def test_main_writes_clean_tape_and_leaves_main_untouched(tmp_path: Path, capsys) -> None:
    fp = _freeze(tmp_path)
    main_log = tmp_path / "forward_log.jsonl"
    rows = [_row("2026-09-07"), _row("2026-09-22"), _row("2026-10-12"), _row("2026-10-13")]
    write_rows(main_log, rows)
    before = main_log.read_text(encoding="utf-8")

    out = tmp_path / "frozen" / "forward_log.jsonl"
    assert main(["--freeze", str(fp), "--log", str(main_log), "--out", str(out)]) == 0
    assert [r["date"] for r in read_rows(out)] == ["2026-10-12", "2026-10-13"]
    assert main_log.read_text(encoding="utf-8") == before
    assert "excluded 2 row(s)" in capsys.readouterr().out


def test_main_writes_empty_tape_when_no_log_exists(tmp_path: Path) -> None:
    fp = _freeze(tmp_path)
    out = tmp_path / "frozen" / "forward_log.jsonl"
    assert main(["--freeze", str(fp), "--log", str(tmp_path / "missing.jsonl"), "--out", str(out)]) == 0
    assert out.exists() and out.read_text(encoding="utf-8") == ""


def _workflow_step(name: str) -> dict:
    path = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "scheduled-paper.yml"
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    return next(s for s in doc["jobs"]["forward-step"]["steps"] if s.get("name") == name)


def test_workflow_seeds_tape_with_the_script() -> None:
    run = _workflow_step("Create isolated worktree at the frozen commit")["run"]
    assert "scripts/seed_forward_tape.py" in run, "worktree seeding must use the post-freeze filter"
    assert "cp forward_log.jsonl" not in run, "raw copy would re-admit pre-freeze evidence"
    assert '"$FROZEN_TREE/forward_log.jsonl"' in run


def test_forward_report_sees_the_seeded_tape() -> None:
    """The report step runs in the frozen worktree on the SAME tape the step
    wrote. If it read main's full tape instead, it would grade excluded rows
    and the dashboard/CLI would disagree about how many days exist.
    """
    step = _workflow_step("Write the forward audit report")
    run = step["run"]
    assert step["env"].get("LOG_FILE") == "forward_log.jsonl", "report must use the step's log"
    assert "forward --report" in run
    assert '--log-file "$LOG_FILE"' in run
    assert step.get("working-directory", "").endswith("/frozen")


def test_audit_report_is_staged_before_the_worktree_is_removed() -> None:
    path = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "scheduled-paper.yml"
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    steps = doc["jobs"]["forward-step"]["steps"]
    staging = next(s for s in steps if s.get("name") == "Stage evidence for transfer to main")["run"]
    assert '"$FROZEN_TREE/reports"' in staging, "report must be copied out of the frozen tree"
    upload = next(s for s in steps if s.get("name") == "Upload evidence artifacts")
    assert upload["with"]["path"] == "${{ runner.temp }}/staging/"


def test_report_failure_cannot_discard_a_computed_day() -> None:
    """A report failure used to share a `set -e` shell with --step, so staging
    was skipped and an already-computed forward day was lost."""
    step = _workflow_step("Write the forward audit report")
    assert step.get("continue-on-error") is True
    advance = _workflow_step("Advance the prospective paper portfolio one day")
    assert "forward --report" not in advance["run"], "report must not share the step's fail-fast shell"
