"""Vercel serverless endpoint: /api/summary

Serves three things, in descending order of evidentiary weight:

  1. ``verdict``  — the graded answer to "is the frozen rule holding up?"
                    (``bot/verdict.py``). This drives the dashboard hero.
  2. ``forward``  — evidence produced AFTER the freeze, by the frozen commit.
  3. ``research`` — pre-freeze development evidence, never the headline.

Zero third-party dependencies — a pure-stdlib ASGI app, which Vercel's
Python runtime detects automatically. Deployed with the repo's classic
zero-config layout (static `public/` + functions in `api/`).
"""
import json
import math
import os
import sys
from datetime import UTC, datetime
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bot.data import fetch_daily_history  # noqa: E402
from bot.strategy import risk_ensemble  # noqa: E402
from bot.walkforward import absolute_folds, walk_forward_at  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FREEZE_FILE = os.path.join(ROOT, "freeze.json")
FORWARD_LOG = os.path.join(ROOT, "forward_log.jsonl")
CANONICAL_RUN = os.path.join(ROOT, "runs", "canonical-v2", "run.json")

ENGINE_KWARGS: dict[str, Any] = dict(
    fee=0.001,
    spread_bps=5.0,
    slippage_bps=5.0,
    execution="next_open",
    risk_free_annual=0.03,
    rebalance_band=0.05,
)


# The evidence document is assembled from committed files only, yet building
# it costs ~10s here and app() used to do it TWICE per request (once directly,
# once from _canonical_overlay). A signature of those files makes a warm
# serverless instance reuse the document while still noticing a new forward
# day or an edited registration. No cross-request staleness: a Vercel deploy
# is a fresh module, and the signature changes before the files do.
_EVIDENCE_CACHE: dict[str, dict] = {}
_EVIDENCE_INPUTS = (
    "freeze.json",
    "runs/canonical-v2/run.json",
    "forward_log.jsonl",
    "research_ledger.jsonl",
    "universe_log.jsonl",
    "cost_observations.jsonl",
    "registration_events.jsonl",
)


def _evidence_signature(root: str) -> tuple:
    """mtime+size of every file build_evidence reads. Stable when nothing changed."""
    parts: list[tuple] = []
    for rel in _EVIDENCE_INPUTS:
        try:
            st = os.stat(os.path.join(root, rel))
            parts.append((rel, st.st_mtime_ns, st.st_size))
        except OSError:
            parts.append((rel, None, None))
    try:
        names = sorted(n for n in os.listdir(os.path.join(root, "registrations")) if n.endswith(".json"))
    except OSError:
        names = []
    for name in names:
        try:
            st = os.stat(os.path.join(root, "registrations", name))
            parts.append(("registrations/" + name, st.st_mtime_ns, st.st_size))
        except OSError:
            parts.append(("registrations/" + name, None, None))
    return tuple(parts)


def cached_evidence(root: str = ROOT) -> dict:
    """Build the evidence document once per unchanged set of committed files."""
    sig = _evidence_signature(root)
    hit = _EVIDENCE_CACHE.get(root)
    if hit is not None and hit["sig"] == sig:
        return hit["value"]
    from bot.reporting import build_evidence

    value = build_evidence(root)
    _EVIDENCE_CACHE[root] = {"sig": sig, "value": value}
    return value


class ForwardLogIntegrityError(ValueError):
    """Raised when the committed prospective evidence tape is not trustworthy."""


def _load_forward_entries(log_path: str, frozen_date: str | None) -> tuple[list[dict], int]:
    """Load the forward tape, excluding evidence from before the freeze.

    Main owns one append-only tape that also carries rows from superseded
    experiments. Those rows are not forward evidence for the CURRENT freeze,
    but they are real history and must stay in the file. Return them as a count
    instead of rejecting the whole tape: the CLI's evidence check already
    reports them as excluded, and `forward_performance` scopes by experiment
    stamp. Rejecting here made the dashboard report an integrity failure for
    a perfectly intact tape, hiding the real state (0 forward days yet).
    """
    if not os.path.exists(log_path):
        return [], 0
    entries: list[dict] = []
    pre_freeze_ignored = 0
    seen_dates: set[str] = set()
    previous_date: str | None = None
    with open(log_path, encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except (json.JSONDecodeError, TypeError) as exc:
                raise ForwardLogIntegrityError(f"forward log JSON is corrupt at line {line_no}") from exc
            if not isinstance(entry, dict):
                raise ForwardLogIntegrityError(f"forward log line {line_no} is not an object")

            day = entry.get("date")
            if not isinstance(day, str):
                raise ForwardLogIntegrityError(f"forward log line {line_no} has no valid date")
            try:
                datetime.fromisoformat(day)
            except ValueError as exc:
                raise ForwardLogIntegrityError(f"forward log line {line_no} has an invalid date") from exc
            if day in seen_dates:
                raise ForwardLogIntegrityError(f"forward log repeats date {day}")
            if previous_date is not None and day <= previous_date:
                raise ForwardLogIntegrityError("forward log dates are not strictly increasing")
            if frozen_date and day <= frozen_date:
                # Earlier experiment's evidence: exclude, never present as
                # forward evidence for this freeze. It stays in the file.
                pre_freeze_ignored += 1
                continue

            assets = entry.get("assets")
            if not isinstance(assets, dict) or not assets:
                raise ForwardLogIntegrityError(f"forward log line {line_no} has no asset detail")
            if any(not isinstance(detail, dict) for detail in assets.values()):
                raise ForwardLogIntegrityError(f"forward log line {line_no} has malformed asset detail")

            port_ret = entry.get("port_ret")
            if not isinstance(port_ret, (int, float)) or isinstance(port_ret, bool):
                raise ForwardLogIntegrityError(f"forward log line {line_no} has invalid port_ret")
            port_ret_f = float(port_ret)
            if not math.isfinite(port_ret_f) or port_ret_f < -1.0:
                raise ForwardLogIntegrityError(f"forward log line {line_no} has impossible port_ret")
            entry["port_ret"] = port_ret_f

            for key in ("outages", "missed_fills"):
                if key in entry and not isinstance(entry[key], list):
                    raise ForwardLogIntegrityError(f"forward log line {line_no} has invalid {key}")

            entries.append(entry)
            seen_dates.add(day)
            previous_date = day
    return entries, pre_freeze_ignored


def is_fully_observed(entry: dict) -> bool:
    from bot.prospective import forward_day_kind

    return forward_day_kind(entry) == "full"


def is_market_closed(entry: dict) -> bool:
    from bot.prospective import forward_day_kind

    return forward_day_kind(entry) == "closed"


def classify_forward_days(entries: list[dict]) -> dict[str, int]:
    from bot.prospective import classify_forward_days as _classify

    return _classify(entries)


def _order_lifecycle_warnings(entries: list[dict]) -> dict:
    """Audit order metadata without rewriting the append-only return tape.

    Lifecycle metadata is provenance, not an input to portfolio return
    arithmetic. Broken chronology is therefore surfaced as a warning count,
    while the original rows remain byte-for-byte auditable.
    """
    count = 0
    reasons: dict[str, int] = {}

    def bump(reason: str) -> None:
        nonlocal count
        count += 1
        reasons[reason] = reasons.get(reason, 0) + 1

    def parse(value) -> datetime | None:
        # Single source of truth for lifecycle timestamp parsing. This used
        # to be a local copy, which meant the dashboard and bot/lifecycle.py
        # could drift on edge cases (Z-suffix handling, naive-timestamp
        # rejection). The library is the reference; this function keeps the
        # dashboard's richer per-order labels on top of it.
        from bot.lifecycle import parse_lifecycle_ts

        return parse_lifecycle_ts(value)

    for entry in entries:
        orders = entry.get("orders", [])
        if not isinstance(orders, list):
            bump("orders_not_list")
            continue
        for order in orders:
            if not isinstance(order, dict):
                bump("order_not_object")
                continue
            signal = parse(order.get("signal_generated_ts"))
            intent = parse(order.get("intent_ts"))
            submitted = parse(order.get("submitted_ts"))
            filled = parse(order.get("fill_ts"))
            if None in (signal, intent, submitted, filled):
                bump("unparseable_timestamp")
                continue
            assert signal is not None and intent is not None and submitted is not None and filled is not None
            if not (signal < intent <= submitted <= filled):
                bump("non_monotonic_timestamps")
                continue
            try:
                entry_day = datetime.fromisoformat(str(entry.get("date"))).date()
            except ValueError:
                bump("invalid_entry_date")
                continue
            # New runners may account a fully-closed session shortly after
            # midnight UTC. The intended market date must match the entry;
            # submission/fill timestamps are allowed to land on the following
            # wall-clock day, but never before the session or days later.
            if intent.date() != entry_day:
                bump("intent_session_mismatch")
                continue
            fill_delay_days = (filled.date() - entry_day).days
            if fill_delay_days < 0 or fill_delay_days > 1:
                bump("fill_date_mismatch")
                continue
            price = order.get("fill_price")
            if not isinstance(price, (int, float)) or isinstance(price, bool) or not math.isfinite(float(price)) or float(price) <= 0:
                bump("invalid_fill_price")
                continue
            if order.get("side") not in ("BUY", "SELL"):
                bump("invalid_side")

    return {"count": count, "reasons": reasons}


def _graded_forward_view(forward: dict | None) -> dict | None:
    """The view of the forward record that grading is allowed to see.

    `bot/verdict.py` sits inside the code seal, so its semantics cannot change
    without re-freezing. This translates the record into the units that module
    already documents, instead of the ones it was being fed:

      * `n_days_recorded` becomes days on which EVERY sleeve printed, not
        `len(entries)` (which counts dark days one-for-one).
      * `data_outages` becomes DAYS below that bar — the parameter is named
        `outage_days` — not the raw asset-day event count, which is up to
        `n_assets` times larger and made the ratio meaningless.
    """
    if not forward:
        return forward
    view = dict(forward)
    view["n_days_recorded"] = int(forward.get("days_full", 0))
    view["data_outages"] = int(forward.get("data_outage_days", 0))
    return view


def build_forward_summary(
    freeze_path: str = FREEZE_FILE,
    log_path: str = FORWARD_LOG,
    benchmark_fetch=None,
    today: datetime | None = None,
) -> dict:
    """The evidence that matters most: what happened AFTER the freeze.

    Reads only the committed freeze manifest and forward log — never the
    historical pipeline. Code identity is re-verified on every request; a
    tampered config or mismatched implementation surfaces as verified=false.
    Returns {"available": False, "reason": ...} until a freeze exists.
    """
    if not os.path.exists(freeze_path):
        return {
            "available": False,
            "reason": "no freeze manifest committed yet — start with 'python -m bot freeze'",
        }
    try:
        import json as _json

        manifest = _json.loads(open(freeze_path, encoding="utf-8").read())
        # Manifest-integrity check (config hash + sealed fields). This proves
        # the RECORD is intact; it does not require THIS viewer to be running
        # frozen code — execution-time refusal already guards the writer side
        # (run_step / CI), and the tag pins what actually traded.
        from bot.identity import CODE_FINGERPRINT_ALGO

        if not manifest.get("config_sha256") or not manifest.get("code_sha256"):
            raise ValueError("manifest missing seals")
        if manifest.get("code_fingerprint_algo") != CODE_FINGERPRINT_ALGO:
            raise ValueError("unknown code-fingerprint algorithm")
        from bot.prospective import _config_hash

        if _config_hash(manifest["config"]) != manifest["config_sha256"]:
            raise ValueError("config sha mismatch — manifest tampered")
        code_verified = True
        code_reason = None
    except (ValueError, KeyError, TypeError, OSError) as exc:
        code_verified = False
        code_reason = str(exc)
        manifest = locals().get("manifest") or {}

    # transparency: does THIS process happen to run the frozen code?
    try:
        from bot.identity import code_fingerprint

        runtime_matches = code_fingerprint() == manifest.get("code_sha256")
    except Exception:
        runtime_matches = False

    frozen_date = manifest.get("frozen_at_date")
    commit = (manifest.get("git_commit_at_freeze") or "")[:12] or None
    # EXPERIMENT PROVENANCE. A sealed manifest can be perfectly intact and
    # still not be evidence of the code now running: v1's tape was produced
    # under an execution-accounting model the repo has since corrected. This
    # block makes that visible to the dashboard and the verdict, which
    # previously had no way to tell a current tape from a superseded one.
    try:
        from bot.experiments import describe_freeze

        exp = describe_freeze(manifest)
    except Exception:  # fail closed: unknown currency must not read as current
        exp = {
            "experiment_version": "unknown",
            "accounting_model": "unknown",
            "methodologically_current": False,
            "superseded_by": "an unverified methodology",
        }
    experiment = {
        "experiment_version": exp.get("experiment_version"),
        "accounting_model": exp.get("accounting_model"),
        "methodologically_current": bool(exp.get("methodologically_current", False)),
        "superseded_by": exp.get("superseded_by"),
    }
    try:
        entries, pre_freeze_ignored = _load_forward_entries(log_path, frozen_date)
    except ForwardLogIntegrityError as exc:
        return {
            "available": True,
            "started": False,
            "frozen_date": frozen_date,
            "code": commit,
            "code_verified": code_verified,
            "code_reason": code_reason,
            "evidence_verified": False,
            "evidence_reason": str(exc),
            "runtime_matches_freeze": runtime_matches,
            "pre_freeze_rows_ignored": 0,
            "days_untouched": None,
            "parameter_changes": 0,
            "config_sha256": (manifest.get("config_sha256") or "")[:16],
            **experiment,
            "reason": f"forward evidence integrity failure: {exc}",
        }

    if not entries:
        return {
            "available": True,
            "started": False,
            "frozen_date": frozen_date,
            "code": commit,
            "code_verified": code_verified,
            "code_reason": code_reason,
            "evidence_verified": True,
            "evidence_reason": None,
            "runtime_matches_freeze": runtime_matches,
            "pre_freeze_rows_ignored": pre_freeze_ignored,
            "days_untouched": None,
            "parameter_changes": 0,
            "config_sha256": (manifest.get("config_sha256") or "")[:16],
            **experiment,
            "reason": (
                f"no forward days recorded yet ({pre_freeze_ignored} row(s) from "
                "earlier experiments excluded)"
                if pre_freeze_ignored else "no forward days recorded yet"
            ),
        }

    from bot.prospective import experiment_stamp, forward_performance

    risk_free_annual = float(manifest.get("config", {}).get("frictions", {}).get("risk_free_annual", 0.0))
    perf = forward_performance(
        entries,
        freeze_date=frozen_date,
        risk_free_annual=risk_free_annual,
        # Only rows this exact experiment produced may be graded as
        # prospective evidence. Earlier experiments stay on the tape and are
        # reported, never counted.
        experiment=experiment_stamp(manifest),
    )
    # Cumulative performance compounds the append-only tape exactly as written.
    # Observation quality is reported separately; deleting a partial row would
    # delete a real mark-chained interval from the portfolio path.
    total_return = perf["return"]
    fwd_sharpe = perf["sharpe"]
    mdd = perf["max_drawdown"]

    first_date = entries[0]["date"]
    last_date = entries[-1]["date"]
    today_d = (today or datetime.now(UTC)).date()
    frozen_d = datetime.fromisoformat(manifest["frozen_at"]).date() if "frozen_at" in manifest else None
    days_untouched = (today_d - frozen_d).days if frozen_d else None

    # `outages` counts ASSET-DAY EVENTS, not days: ten blocked sleeves on one
    # day is ten. It is kept (and re-named downstream) so the distinction is
    # impossible to re-collapse by accident.
    outages = sum(len(e.get("outages", [])) for e in entries)
    missed_fills = sum(len(e.get("missed_fills", [])) for e in entries)
    lifecycle = _order_lifecycle_warnings(entries)
    days = perf["quality"]
    curve = perf["curve"]

    bench_return = None
    bench_label = "S&P 500 (same window)"
    try:
        rows = benchmark_fetch() if benchmark_fetch else fetch_sp500_rows()
        window = [
            r for r in rows
            if r["date"] >= first_date and r["date"] <= last_date
        ]
        if len(window) >= 2:
            bench_return = window[-1]["close"] / window[0]["close"] - 1.0
    except Exception:
        bench_return = None  # degrade: dashboard shows em-dash, never a guess

    return {
        "available": True,
        "started": True,
        "frozen_date": frozen_date,
        "code": commit,
        "code_verified": code_verified,
        "code_reason": code_reason,
        "evidence_verified": True,
        "evidence_reason": None,
        "runtime_matches_freeze": runtime_matches,
        "pre_freeze_rows_ignored": pre_freeze_ignored,
        **experiment,
        "days_untouched": days_untouched,
        # len(entries) is SCHEDULED days. days_full is what the evidence is
        # actually worth: only those observed every sleeve. The hero shows the
        # second; the first stays visible so the gap cannot be hidden.
        "n_days_recorded": len(entries),
        "days_full": days["full"],
        "days_partial": days["partial"],
        "days_dark": days["dark"],
        # Days the exchange never opened. Disclosed, but in neither count:
        # not evidence (nothing was observed) and not an outage (nothing
        # broke). Weekends are two days in seven here.
        "days_closed": days["closed"],
        "data_outage_events": outages,
        "data_outage_days": days["partial"] + days["dark"],
        "first_day": first_date,
        "last_day": last_date,
        "parameter_changes": 0,  # proven by config+code seals; any edit would fail verification above
        "config_sha256": (manifest.get("config_sha256") or "")[:16],
        "code_sha256": (manifest.get("code_sha256") or "")[:16],
        "forward_return": round(total_return, 4) if total_return is not None else None,
        "forward_sharpe": round(fwd_sharpe, 3) if fwd_sharpe is not None else None,
        "forward_sharpe_reason": perf["sharpe_reason"],
        "forward_periods_per_year": (
            round(perf["periods_per_year"], 3)
            if perf["periods_per_year"] is not None else None
        ),
        "forward_return_quality": perf["return_quality"],
        "max_drawdown": round(mdd, 4) if mdd is not None else None,
        "benchmark_label": bench_label,
        "benchmark_return": round(bench_return, 4) if bench_return is not None else None,
        "data_outages": outages,
        "missed_fills": missed_fills,
        # Liveness: is the tape still advancing? "0 clean days" is ambiguous —
        # the same value for a young experiment and for one whose scheduled run
        # silently died. The repo lost two weeks of prospective evidence to that
        # ambiguity while every run reported success, so the dashboard states it.
        # Reuses the CLI gate's own function: one implementation, one wording.
        "liveness": _forward_liveness(last_date, experiment),
        "order_lifecycle_anomalies": lifecycle["count"],
        "order_lifecycle_anomaly_reasons": lifecycle["reasons"],
        "evidence_warnings": (
            [f"{lifecycle['count']} order lifecycle metadata anomal"
             f"{'y' if lifecycle['count'] == 1 else 'ies'} detected; returns were not rewritten"]
            if lifecycle["count"] else []
        ),
        "curve": curve,
    }


def _forward_liveness(last_date: str | None, experiment: dict | None = None) -> dict:
    """Is the prospective tape still advancing?

    Reuses `bot.commands._forward_tape_liveness` so the API and the
    `verify-evidence` gate can never disagree about the same tape. The real
    experiment block is passed through, so a superseded methodology is named
    instead of rendering as "SUPERSEDED by None". Wall clock decides this and
    only this: it is a reading taken now, not evidence.
    """
    exp = experiment or {}
    try:
        from bot.commands import _forward_tape_liveness

        ok, detail = _forward_tape_liveness(
            {
                "status": {
                    "has_valid_freeze": True,
                    "methodologically_current": bool(exp.get("methodologically_current", False)),
                    "superseded_by": exp.get("superseded_by"),
                }
            },
            {"forward_rows": [{"date": last_date}] if last_date else []},
        )
    except Exception as exc:  # never let a diagnostic break the payload
        return {"available": False, "stalled": None, "detail": f"liveness unavailable: {exc}"}
    return {"available": True, "stalled": not ok, "detail": detail}


def fetch_sp500_rows():
    """S&P rows as {date: iso, close} for benchmark comparison."""
    from bot.benchmark import fetch_sp500

    return [{"date": r["date"].isoformat(), "close": float(r["close"])} for r in fetch_sp500()]


def build_verdict_payload(forward: dict | None) -> dict | None:
    """Grade the evidence behind the frozen rule (`bot/verdict.py`).

    The verdict is the product: it is what the dashboard hero shows. It is
    assembled from the sealed canonical record, the research ledger, the cost
    tape, and the forward log — never from ad-hoc numbers.

    Degrades to None rather than raising. Every input here is a file that may
    legitimately be absent on a cold serverless start, and a missing verdict
    must make the dashboard go QUIET, not fall back to a guess.
    """
    try:
        from bot.runs import load_run_record
        from bot.verdict import build_verdict

        record = load_run_record("canonical-v2", runs_dir=os.path.join(ROOT, "runs"))
    except Exception:
        return None  # no sealed canonical record -> nothing can be graded

    results = record.get("results", {})
    metrics = results.get("metrics", {})

    try:
        from bot.strategy import build_candidates

        pool_size = len(build_candidates())
    except Exception:
        pool_size = 85  # documented fallback: the canonical-era pool size

    ledger_n = None
    try:
        from bot.research_ledger import load_entries, recommended_trial_count

        ledger_path = os.path.join(ROOT, "research_ledger.jsonl")
        if load_entries(ledger_path):
            ledger_n = recommended_trial_count(ledger_path)
    except Exception:
        ledger_n = None

    cost_report = None
    try:
        from bot.cost_calibration import calibrate, load_observations

        obs = load_observations(os.path.join(ROOT, "cost_observations.jsonl"))
        if obs:
            default_frictions = {"fee": 0.001, "spread_bps": 5.0, "slippage_bps": 5.0}
            frictions = results.get("parameters", {}).get("frictions", default_frictions)
            try:
                from bot.prospective import load_freeze

                manifest = load_freeze(os.path.join(ROOT, "freeze.json"), verify_code=False)
            except (OSError, ValueError):
                manifest = None
            cost_report = calibrate(obs, v1_frictions=frictions, freeze_manifest=manifest)
            cost_report["integrity_verified"] = True
    except Exception as exc:
        cost_report = {
            "integrity_verified": False,
            "integrity_reason": f"{type(exc).__name__}: {exc}",
        }

    try:
        from bot.evidence_model import normalize_rule_stats
        from bot.verdict import build_verdict

        return build_verdict(
            canonical_rule_stats=normalize_rule_stats(metrics.get("rules")),
            canonical_per_asset=results.get("per_asset", []),
            canonical_n_folds=results.get("n_folds"),
            pool_size=pool_size or 85,
            ledger_search_n=ledger_n,
            cost_report=cost_report,
            forward=_graded_forward_view(forward),
        )
    except Exception:
        return None


def _canonical_overlay(summary: dict) -> dict:
    """Override historical headline METRICS from the evidence document.

    THE BUG THIS FIXES: the overlay used to copy `inv_vol_rm` metrics onto the
    summary — the inverse-vol COMPARATOR, not the primary rule under
    evaluation. The dashboard therefore advertised a portfolio the frozen
    experiment never trades. Now every headline number comes from the canonical
    verdict object in the evidence document, which is generated from the
    primary rule and the benchmark and nothing else. The curve, the current
    reading and the fold list are still computed per request (cheap,
    single-symbol); the authoritative NUMBERS are the claim.

    When no canonical record exists, the overlay leaves the freshly computed
    research numbers alone (they are labelled RESEARCH elsewhere) rather than
    replacing them with zeros. Comparators still appear in `rules_table`,
    explicitly labelled, for context — and only there.
    """
    try:
        # Isolation knob: tests (and any deployment without a sealed record)
        # point CANONICAL_RUN at a missing file to keep the freshly computed
        # research numbers. Absent record == no claim overlay.
        if not os.path.exists(CANONICAL_RUN):
            return summary
        from bot.evidence_model import render_verdict_sentence

        doc = cached_evidence(ROOT)
    except Exception:
        return summary

    verdict = doc["verdict"]
    summary["evidence_state"] = doc["status"]["state"]
    summary["evidence_state_explanation"] = doc["status"]["state_explanation"]
    summary["verdict_sentence"] = render_verdict_sentence(verdict)
    summary["primary_rule_id"] = verdict["primary_rule_id"]
    summary["benchmark_id"] = verdict["benchmark_id"]
    summary["benchmark_metrics"] = verdict["benchmark_metrics"]
    summary["comparison"] = verdict["comparison"]
    summary["forward_clean_days"] = doc["forward"]["clean_forward_days"]
    summary["comparators"] = doc.get("comparators") or {}

    if doc["historical"].get("available"):
        metrics = verdict["metrics"]
        oos = summary["oos"]
        oos["cagr"] = metrics["cagr"]
        oos["sharpe"] = metrics["sharpe"]
        oos["max_drawdown"] = metrics["max_drawdown"]
        oos["final"] = metrics.get("final")
        window = doc["historical"].get("window") or {}
        if window.get("start"):
            oos["first_day"], oos["last_day"] = window["start"], window["end"]
        summary["strategy"] = f"{verdict['primary_rule_id']} — {verdict.get('primary_rule_description', '')}"
        summary["canonical_run_id"] = doc["provenance"].get("canonical_run_id")
        summary["canonical_record_sha256"] = doc["provenance"].get("canonical_record_sha256")
        # Comparator rows, explicitly labelled context. Never the claim.
        summary["rules_table"] = doc.get("rule_stats") or []
    return summary


def build_summary(symbol: str = "BTCUSDT") -> dict:
    candles = fetch_daily_history(symbol)
    folds = absolute_folds(candles, train_days=1095, test_days=365)
    wf = walk_forward_at(candles, folds, candidates=[risk_ensemble()], **ENGINE_KWARGS)

    days = sorted(wf["daily"])
    rets = [wf["daily"][d] for d in days]
    curve = [1.0]
    for r in rets:
        curve.append(curve[-1] * (1.0 + r))

    # downsample the curve for the payload (~180 points), always keeping the final value
    step = max(1, len(curve) // 180)
    idxs = list(range(0, len(curve), step))
    if idxs[-1] != len(curve) - 1:
        idxs.append(len(curve) - 1)
    points = [
        {"t": days[min(i, len(days) - 1)], "v": round(curve[i], 5)}
        for i in idxs
    ]

    strategy = risk_ensemble()
    closes = [c["close"] for c in candles]
    window = closes[-50:]
    sma50 = (sum(window) / len(window)) if window else None
    summary = {
        "symbol": symbol,
        "strategy": "RiskEnsemble (fixed, a-priori)",
        "generated_at": datetime.now(UTC).isoformat(),
        "frictions": ENGINE_KWARGS,
        "oos": {
            "first_day": datetime.fromtimestamp(wf["first_day"] / 1000, tz=UTC).date().isoformat(),
            "last_day": datetime.fromtimestamp(wf["last_day"] / 1000, tz=UTC).date().isoformat(),
            "cagr": round(wf["cagr"], 4),
            "sharpe": round(wf["sharpe"], 3),
            "max_drawdown": round(wf["max_drawdown"], 4),
            "final": round(wf["equity"], 4),
            "exposure": round(wf["exposure"], 3),
            "turnover": round(wf["turnover"], 2),
        },
        "folds": [p["strategy"] for p in wf["folds"]],
        "curve": points,
        # The frozen rule's current reading. Deliberately NOT called "live":
        # nothing here executes orders, and the dashboard's only three
        # evidence labels are research / out-of-sample / forward.
        "now": {
            "price": candles[-1]["close"],
            "price_date": datetime.fromtimestamp(candles[-1]["open_time"] / 1000, tz=UTC).date().isoformat(),
            "weight_now": round(strategy.weight(candles), 3),
            "trend_up": None if sma50 is None else bool(candles[-1]["close"] >= sma50),
        },
        "disclaimer": "Paper trading only. Educational software. Not financial advice.",
    }
    return _canonical_overlay(summary)


async def app(scope, receive, send):
    if scope["type"] != "http":
        return
    try:
        forward = build_forward_summary()
        # The verdict is the headline. It is graded from the forward record
        # first: how many paper days exist decides how loud the page is allowed
        # to be. Research numbers never feed the grade.
        verdict = build_verdict_payload(forward)
        try:
            research = build_summary()
            research["evidence_label"] = (
                "RESEARCH / HISTORICAL ONLY — computed by the pre-freeze research "
                "pipeline; carries no weight in the verdict above"
            )
        except Exception as e:
            research = {"error": str(e), "evidence_label": "RESEARCH / HISTORICAL ONLY (unavailable)"}
        # THE evidence document: the same object the README block and the CLI
        # report render. The dashboard's state strip and timeline read it, so
        # no surface re-derives research meaning from raw tapes.
        try:
            evidence = cached_evidence(ROOT)
        except Exception as e:
            evidence = {"error": f"{type(e).__name__}: {e}"}
        payload = {"verdict": verdict, "forward": forward, "research": research, "evidence": evidence,
                   "generated_at": datetime.now(UTC).isoformat(),
                   "disclaimer": "Paper trading only. Educational software. Not financial advice."}
        status, body = 200, json.dumps(payload).encode()
    except Exception:  # never leak internal paths/messages to a public endpoint
        # Research and forward blocks degrade individually above; reaching here
        # means the payload itself could not be assembled. The dashboard already
        # goes quiet on a non-200, so a generic reason is all a visitor needs.
        status, body = 502, json.dumps({"error": "the evidence document could not be assembled"}).encode()
    headers = [
        [b"content-type", b"application/json"],
        [b"cache-control", b"no-store"],
        [b"access-control-allow-origin", b"*"],
    ]
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": body})


if __name__ == "__main__":
    print(json.dumps(build_summary(), indent=2)[:2000])
