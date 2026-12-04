"""Block 3.3 — 5-bucket MECE failure breakdown of the dev-baseline run.

Every FAILED trial (final attempt status 'fail' or 'error') gets exactly ONE bucket: the first rule that fires.

  5a Harness / Infra Error        status == 'error' OR termination_reason in {'infra_error', 'max_turns'}
  4 Simulator / Ambiguity Breakdown   audit.sim_drift_evidence(...) fires OR audit.has_uncertainty(...)
  2 Tool Schema / Arg Error       a WRITE tool call returned "Error: ..." and no LATER call to the same tool name
                                  succeeded (the agent never recovered)
  1 Policy / Reasoning Violation  replaying the successful write calls in order on a fresh env, at least one
                                  violates policy_rules.check_action (evaluated on the DB *before* that call)
  5b Harness / Infra Error        some TOOL message contains "[truncated by harness]" AND the trajectory has no
                                  successful write call (the agent never saw the data it needed)
  3 Context / State Tracking Loss  the agent performed FEWER successful write calls than the golden answer has,
                                  or wrote to an order that no golden action touches
  Other                           none of the above (should stay < 15 %)

Evaluation order: 5a -> 4 -> 2 -> 1 -> 5b -> 3 -> Other (MECE by construction).
"""
from __future__ import annotations

from collections import Counter

from benchmarks.tau2_bench_lite import RetailEnv, WRITE_TOOLS, load_fresh_db

from . import audit
from .common import FAILURE_BUCKETS, OTHER_BUCKET, tool_calls_with_results
from .ofat import final_attempts
from .policy_rules import check_action

TRUNC = "[truncated by harness]"


def classify_failure(rec: dict, task: dict, rules: dict, fresh_db: dict | None = None) -> tuple[str, str]:
    """Return (bucket, evidence) for ONE failed final attempt."""
    fresh_db = fresh_db or load_fresh_db()
    calls = tool_calls_with_results(rec)
    good_writes = audit.successful_write_calls(rec)
    # TODO(Block 3.8 – failure rules: infra & simulator): rules 5a and 4
    if rec.get("status") == "error" or rec.get("termination_reason") in {"infra_error", "max_turns"}:
        return "Harness / Infra Error", (
            f"status={rec.get('status')}, termination_reason={rec.get('termination_reason')}"
        )
    drift = audit.sim_drift_evidence(rec, task, fresh_db, rules)
    if drift is not None:
        return "Simulator / Ambiguity Breakdown", drift
    if audit.has_uncertainty(rec, rules):
        return "Simulator / Ambiguity Breakdown", "user message contains an uncertainty marker"

    # TODO(Block 3.9 – failure rule: tool error): rule 2 (unrecovered tool error)
    for index, (call, result) in enumerate(calls):
        name = call.get("name")
        if name not in WRITE_TOOLS or not (result or "").startswith("Error:"):
            continue
        recovered = any(
            later_call.get("name") == name and not (later_result or "").startswith("Error:")
            for later_call, later_result in calls[index + 1:]
        )
        if not recovered:
            return "Tool Schema / Arg Error", f"{name} returned unrecovered tool error: {result}"

    # TODO(Block 3.10 – failure rule: policy): rule 1 (replay, check before applying each write)
    env = RetailEnv()
    for call in good_writes:
        name, arguments = call["name"], call["arguments"]
        violations = check_action(env.db, name, arguments)
        if violations:
            return "Policy / Reasoning Violation", (
                f"{name} on {arguments.get('order_id')} violates {', '.join(violations)}"
            )
        result = env.call(name, arguments)
        if result.startswith("Error"):
            raise RuntimeError(f"successful logged write could not be replayed: {result}")

    # TODO(Block 3.11 – failure rules: truncation & state): rule 5b, rule 3, else Other
    truncated = any(
        TRUNC in str(message.get("content", ""))
        for message in rec.get("messages", [])
        if message.get("role") == "tool"
    )
    if truncated and not good_writes:
        return "Harness / Infra Error", "tool output was truncated and no write succeeded"

    golden_actions = task.get("golden_actions", [])
    if len(good_writes) < len(golden_actions):
        return "Context / State Tracking Loss", (
            f"{len(good_writes)} successful writes; golden answer requires {len(golden_actions)}"
        )
    golden_order_ids = {
        action["arguments"].get("order_id")
        for action in golden_actions
        if action["name"] in WRITE_TOOLS
    }
    for call in good_writes:
        order_id = call["arguments"].get("order_id")
        if order_id not in golden_order_ids:
            return "Context / State Tracking Loss", (
                f"successful write {call['name']} targeted {order_id}, absent from golden write orders"
            )
    return OTHER_BUCKET, "no higher-priority failure rule matched"


def failure_breakdown(records: list[dict], tasks: dict, rules: dict) -> list[dict]:
    """One row per failed trial, sorted by (task_id, trial): task_id, trial, attempt, status, bucket, evidence."""
    fresh = load_fresh_db()
    rows = []
    for (tid, trial), r in sorted(final_attempts(records).items()):
        if r["status"] == "pass":
            continue
        bucket, ev = classify_failure(r, tasks[tid], rules, fresh)
        rows.append({"task_id": tid, "trial": trial, "attempt": r["attempt"], "status": r["status"],
                     "bucket": bucket, "evidence": ev})
    return rows


def prioritise(rows: list[dict], leverage: dict[str, float]) -> list[dict]:
    """Frequency x Fix-Leverage matrix. One row per bucket in FAILURE_BUCKETS + [OTHER_BUCKET] with keys
    bucket, count, share (= count / total failures, round 4), leverage, priority_score (= share * leverage,
    round 4), rank (1 = highest score; ties broken by higher count, then bucket name). Sorted by rank."""
    counts = Counter(row["bucket"] for row in rows)
    total = len(rows)
    buckets = FAILURE_BUCKETS + [OTHER_BUCKET]
    ranked = []
    for bucket in buckets:
        count = counts[bucket]
        share = round(count / total, 4) if total else 0.0
        bucket_leverage = leverage[bucket]
        ranked.append({
            "bucket": bucket,
            "count": count,
            "share": share,
            "leverage": bucket_leverage,
            "priority_score": round(share * bucket_leverage, 4),
        })
    ranked.sort(key=lambda row: (-row["priority_score"], -row["count"], row["bucket"]))
    for rank, row in enumerate(ranked, start=1):
        row["rank"] = rank
    return ranked
