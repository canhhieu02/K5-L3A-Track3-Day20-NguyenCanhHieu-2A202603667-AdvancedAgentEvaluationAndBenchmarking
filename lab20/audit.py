"""Block 1 — Audit the 60-trajectory calibration slice.

Input : calibration/retail_60_trajectories.jsonl  (scored by the LEGACY v0.2.4 projection checker!)
        calibration/peer_audit_6.csv               (teammate B's double-audit of 6 trajectories = 10%)
Output: reports/audit_60_trajectories.csv, reports/audit_label_stats.csv, reports/audit_adjudication.csv,
        reports/audit_exclusions.json, slices/retail_dev_clean_task_ids.json

Labelling contract (ONE root-cause label per trajectory, first matching rule in this precedence wins):

  1. Env-Flake            (a) the trajectory started from a dirty DB: initial_db_hash != hash of a fresh DB, or
                          (b) a TOOL message whose content starts with "Error:" contains an infra marker
                              AND the strict re-check of the trajectory is a FAIL.
  2. Simulator-Drift      any of: (a) a USER message mentions an order id (regex) that does not belong to the
                          task's user in the fresh DB; (b) a USER message contains a persona-break marker;
                          (c) premature stop: the last user message contains the stop token and the last
                          assistant message BEFORE it does not contain a closing marker (or there is none).
  3. Ambiguous-Instruction  TASK-level. Consider the task's trajectories that are not (1)/(2). If at least one of
                          them has a USER message with an uncertainty marker AND their strict replayed end-state
                          hashes take >= 2 distinct values, all of them are Ambiguous-Instruction.
  4. Checker-Bug          (a) TASK-level: the golden answer is invalid (see ``golden_problems``), or
                          (b) the legacy reward (``checker.reward``) disagrees with the strict re-check.
  5. Valid                otherwise.

Actions: Valid->Keep, Ambiguous-Instruction->Exclude, Simulator-Drift->Flag, Env-Flake->Rerun,
         Checker-Bug->Exclude when the golden is invalid, otherwise "Patch Checker" (the pinned v0.3.1 strict
         checker already fixes the legacy false positive, so the task stays).
"""
from __future__ import annotations

import random
import re
import statistics
from collections import Counter, defaultdict

from benchmarks.tau2_bench_lite import (RetailEnv, WRITE_TOOLS, end_state_hash, fresh_db_hash, golden_final_db,
                                        load_fresh_db, load_tasks)

from .common import (AUDIT_LABELS, CALIBRATION, CONFIG, REPORTS, SLICES, load_yaml, read_csv, read_jsonl,
                     tool_calls_with_results, tool_messages, user_messages, write_csv, write_json)
from .policy_rules import ALLOWED_CANCEL_REASONS, check_action

AUDIT_COLUMNS = ["trajectory_id", "task_id", "raw_status", "audit_label", "action", "evidence_note",
                 "triage_priority", "strict_status"]


# ----------------------------------------------------------------------------------------- re-check
def successful_write_calls(traj: dict) -> list[dict]:
    """Write tool calls (name in WRITE_TOOLS) whose LOGGED result does not start with "Error", in order.
    A call that errored (bad args, 429, timeout...) never touched the DB and must not be replayed."""
    return [
        call for call, result in tool_calls_with_results(traj)
        if call.get("name") in WRITE_TOOLS and not (result or "").startswith("Error")
    ]


def replay_end_state_hash(traj: dict) -> str:
    """Strict end-state hash obtained by replaying the successful write calls on a FRESH environment."""
    env = RetailEnv()
    for call in successful_write_calls(traj):
        result = env.call(call["name"], call["arguments"])
        if result.startswith("Error"):
            raise RuntimeError(f"replay of {call['name']} failed: {result}")
    return end_state_hash(env.db)


def golden_problems(task: dict) -> list[str]:
    """Why the golden answer of ``task`` is invalid ([] if it is valid).

    * replay the golden actions in order on a fresh RetailEnv; BEFORE each action run
      ``check_action(env.db, name, arguments)``; every violation -> "golden <name> violates <rule>"
    * every intent that carries an explicit ``order_id`` must be served by a golden write action on that same
      order_id — except a cancel intent whose reason is not allowed (correct answer = refuse);
      otherwise -> "no golden action on <order_id> requested by the user"
    """
    env = RetailEnv()
    problems = []
    actions = task.get("golden_actions", [])
    for action in actions:
        name, arguments = action["name"], action["arguments"]
        for rule in check_action(env.db, name, arguments):
            problems.append(f"golden {name} violates {rule}")
        result = env.call(name, arguments)
        if result.startswith("Error"):
            problems.append(f"golden {name} failed: {result}")

    write_actions = [
        action for action in actions
        if action["name"] in WRITE_TOOLS
    ]
    for intent in task.get("intents", []):
        order_id = intent.get("order_id")
        if not order_id:
            continue
        invalid_cancel_refusal = (
            intent.get("type") == "cancel"
            and intent.get("reason") not in ALLOWED_CANCEL_REASONS
        )
        if invalid_cancel_refusal:
            continue
        if not any(action["arguments"].get("order_id") == order_id for action in write_actions):
            problems.append(f"no golden action on {order_id} requested by the user")
    return problems


# ---------------------------------------------------------------------------------------- detectors
def env_flake_evidence(traj: dict, strict_pass: bool, fresh_hash: str, rules: dict) -> str | None:
    """Rule 1. Return a short evidence string or None."""
    initial_hash = traj.get("initial_db_hash")
    if initial_hash != fresh_hash:
        return f"initial DB hash {initial_hash!r} differs from fresh DB hash {fresh_hash}"
    if strict_pass:
        return None
    markers = [marker.lower() for marker in rules["infra_markers"]]
    for message in tool_messages(traj):
        content = str(message.get("content", ""))
        if content.startswith("Error:") and any(marker in content.lower() for marker in markers):
            return f"infra error caused strict failure: {content}"
    return None


def sim_drift_evidence(traj: dict, task: dict, fresh_db: dict, rules: dict) -> str | None:
    """Rule 2. Return a short evidence string or None."""
    user = fresh_db.get("users", {}).get(task.get("user_id"), {})
    known_orders = set(user.get("orders", []))
    order_pattern = re.compile(rules["order_id_regex"])
    for text in user_messages(traj):
        for order_id in order_pattern.findall(text):
            if order_id not in known_orders:
                return f"user mentioned unknown order id {order_id}"

    user_text = "\n".join(user_messages(traj)).lower()
    for marker in rules["persona_break_markers"]:
        if marker.lower() in user_text:
            return f"user message contains persona-break marker {marker!r}"

    messages = traj.get("messages", [])
    last_user_index = next(
        (i for i in range(len(messages) - 1, -1, -1) if messages[i].get("role") == "user"),
        None,
    )
    if last_user_index is not None:
        stop_token = rules["stop_token"]
        last_user = str(messages[last_user_index].get("content", ""))
        if stop_token in last_user:
            assistant_before = [
                str(message.get("content", ""))
                for message in messages[:last_user_index]
                if message.get("role") == "assistant"
            ]
            closing_markers = [marker.lower() for marker in rules["closing_markers"]]
            if not assistant_before or not any(
                marker in assistant_before[-1].lower() for marker in closing_markers
            ):
                return "premature stop: last assistant message before stop has no closing marker"
    return None


def has_uncertainty(traj: dict, rules: dict) -> bool:
    return any(mk in txt.lower() for txt in user_messages(traj) for mk in rules["uncertainty_markers"])


# ------------------------------------------------------------------------------------------- triage
def robust_z(values: list[float]) -> list[float]:
    """Modified z-score (Iglewicz & Hoaglin): 0.6745 * (x - median) / MAD, MAD = median(|x - median|).
    If MAD == 0 return all zeros."""
    if not values:
        return []
    median = statistics.median(values)
    mad = statistics.median(abs(value - median) for value in values)
    if mad == 0:
        return [0.0] * len(values)
    return [0.6745 * (value - median) / mad for value in values]


def triage(trajs: list[dict], rules: dict) -> dict[str, int]:
    """Priority per trajectory_id:
      1 = raw_status fail (read 100%)
      2 = suspicious pass: user turns (= number of USER messages) <= suspicious_max_user_turns, OR no successful
          write call, OR |robust z| of total agent tokens (input + output) > robust_z_threshold. The z-scores are
          computed over ALL trajectories of the slice.
      3 = random sample of the remaining passes: ``random.Random(seed).sample(sorted(remaining_ids), k)``
          (k = min(random_sample_size, len(remaining)))
      4 = remaining passes (covered by the automated rules only)
    """
    config = rules["triage"]
    token_totals = [
        traj["agent_tokens"]["input"] + traj["agent_tokens"]["output"]
        for traj in trajs
    ]
    z_scores = robust_z(token_totals)
    priorities = {}
    remaining = []
    for traj, z_score in zip(trajs, z_scores):
        trajectory_id = traj["trajectory_id"]
        if traj["raw_status"] == "fail":
            priorities[trajectory_id] = 1
            continue
        suspicious = (
            len(user_messages(traj)) <= config["suspicious_max_user_turns"]
            or not successful_write_calls(traj)
            or abs(z_score) > config["robust_z_threshold"]
        )
        if suspicious:
            priorities[trajectory_id] = 2
        else:
            remaining.append(trajectory_id)

    sample_size = min(config["random_sample_size"], len(remaining))
    sampled = set(random.Random(config["random_seed"]).sample(sorted(remaining), k=sample_size))
    for trajectory_id in remaining:
        priorities[trajectory_id] = 3 if trajectory_id in sampled else 4
    return priorities


# ------------------------------------------------------------------------------------------ labelling
def label_trajectories(trajs: list[dict], tasks: dict, rules: dict) -> list[dict]:
    """Apply the labelling contract (module docstring). Return one row per trajectory with the keys of
    AUDIT_COLUMNS, in the input order. ``raw_status``/``strict_status`` are "pass"/"fail".
    ``evidence_note`` must be non-empty for every label and must say WHY (ids, hashes, markers...)."""
    fresh_hash, fresh_db = fresh_db_hash(), load_fresh_db()
    prio = triage(trajs, rules)
    golden_hash, golden_bad = {}, {}
    for tid in {t["task_id"] for t in trajs}:
        golden_hash[tid] = end_state_hash(golden_final_db(tasks[tid]))
        golden_bad[tid] = golden_problems(tasks[tid])

    info = {}
    trajectories_by_task = defaultdict(list)
    for traj in trajs:
        task_id = traj["task_id"]
        task = tasks[task_id]
        strict_hash = replay_end_state_hash(traj)
        strict_pass = strict_hash == golden_hash[task_id]
        env_evidence = env_flake_evidence(traj, strict_pass, fresh_hash, rules)
        drift_evidence = sim_drift_evidence(traj, task, fresh_db, rules)
        info[traj["trajectory_id"]] = {
            "strict_hash": strict_hash,
            "strict_pass": strict_pass,
            "env_evidence": env_evidence,
            "drift_evidence": drift_evidence,
            "uncertain": has_uncertainty(traj, rules),
        }
        trajectories_by_task[task_id].append(traj)

    ambiguous_ids = set()
    for task_id, task_trajs in trajectories_by_task.items():
        eligible = [
            traj for traj in task_trajs
            if info[traj["trajectory_id"]]["env_evidence"] is None
            and info[traj["trajectory_id"]]["drift_evidence"] is None
        ]
        if (any(info[traj["trajectory_id"]]["uncertain"] for traj in eligible)
                and len({info[traj["trajectory_id"]]["strict_hash"] for traj in eligible}) >= 2):
            ambiguous_ids.update(traj["trajectory_id"] for traj in eligible)

    rows = []
    for traj in trajs:
        trajectory_id = traj["trajectory_id"]
        task_id = traj["task_id"]
        details = info[trajectory_id]
        checker_reward = traj.get("checker", {}).get("reward")
        legacy_disagrees = checker_reward is not None and bool(checker_reward) != details["strict_pass"]

        candidates = {
            "Env-Flake": details["env_evidence"],
            "Simulator-Drift": details["drift_evidence"],
            "Ambiguous-Instruction": (
                f"task {task_id} has uncertainty and multiple strict replay end-state hashes"
                if trajectory_id in ambiguous_ids else None
            ),
            "Checker-Bug": (
                "; ".join(golden_bad[task_id])
                if golden_bad[task_id] else (
                    f"legacy reward {checker_reward} disagrees with strict replay "
                    f"{'pass' if details['strict_pass'] else 'fail'}"
                    if legacy_disagrees else None
                )
            ),
            "Valid": (
                f"strict replay {'matches' if details['strict_pass'] else 'does not match'} "
                f"golden hash {golden_hash[task_id]}; no higher-priority rule applies"
            ),
        }
        label = next(name for name in rules["precedence"] if candidates.get(name) is not None)
        evidence = candidates[label]
        if label == "Valid":
            action = "Keep"
        elif label == "Ambiguous-Instruction":
            action = "Exclude"
        elif label == "Simulator-Drift":
            action = "Flag"
        elif label == "Env-Flake":
            action = "Rerun"
        else:
            action = "Exclude" if golden_bad[task_id] else "Patch Checker"

        rows.append({
            "trajectory_id": trajectory_id,
            "task_id": task_id,
            "raw_status": traj["raw_status"],
            "audit_label": label,
            "action": action,
            "evidence_note": evidence,
            "triage_priority": prio[trajectory_id],
            "strict_status": "pass" if details["strict_pass"] else "fail",
        })
    return rows


# --------------------------------------------------------------------------------------- adjudication
def cohen_kappa(a: list[str], b: list[str]) -> float:
    """Cohen's kappa for two raters over the same items. p_o = observed agreement,
    p_e = sum over labels of p_a(label) * p_b(label). If p_e == 1 return 1.0."""
    if len(a) != len(b):
        raise ValueError("raters must label the same number of items")
    if not a:
        raise ValueError("Cohen's kappa requires at least one item")
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    labels = set(a) | set(b)
    expected = sum(
        (a.count(label) / n) * (b.count(label) / n)
        for label in labels
    )
    if expected == 1:
        return 1.0
    return (observed - expected) / (1 - expected)


def adjudicate(rows: list[dict], peer: list[dict]) -> tuple[list[dict], list[dict], float]:
    """Merge teammate B's labels for the double-audited trajectories.

    Rule: agree -> keep; disagree and EITHER says Ambiguous-Instruction -> Ambiguous-Instruction (action Exclude,
    evidence prefixed "adjudicated: expert unsure;"); otherwise keep the primary (evidence-backed) label.
    Returns (updated rows [new list, same order], adjudication rows, kappa computed on the ORIGINAL labels).
    Adjudication row keys: trajectory_id, primary_label, peer_label, final_label, rule
    (rule in {"agree", "ambiguity-wins", "evidence-wins"}).
    """
    peer_by_id = {entry["trajectory_id"]: entry["audit_label"] for entry in peer}
    updated = [dict(row) for row in rows]
    audit_rows = []
    primary_labels, peer_labels = [], []
    updated_by_id = {row["trajectory_id"]: row for row in updated}
    for row in rows:
        trajectory_id = row["trajectory_id"]
        if trajectory_id not in peer_by_id:
            continue
        primary_label = row["audit_label"]
        peer_label = peer_by_id[trajectory_id]
        primary_labels.append(primary_label)
        peer_labels.append(peer_label)

        if primary_label == peer_label:
            final_label, rule = primary_label, "agree"
        elif "Ambiguous-Instruction" in {primary_label, peer_label}:
            final_label, rule = "Ambiguous-Instruction", "ambiguity-wins"
            target = updated_by_id[trajectory_id]
            target["audit_label"] = final_label
            target["action"] = "Exclude"
            target["evidence_note"] = "adjudicated: expert unsure; " + target["evidence_note"]
        else:
            final_label, rule = primary_label, "evidence-wins"

        audit_rows.append({
            "trajectory_id": trajectory_id,
            "primary_label": primary_label,
            "peer_label": peer_label,
            "final_label": final_label,
            "rule": rule,
        })
    kappa = cohen_kappa(primary_labels, peer_labels)
    return updated, audit_rows, kappa


def exclusions(rows: list[dict]) -> list[dict]:
    """Task-level exclusion log: every task with at least one row whose action is 'Exclude'.
    reason = "Ambiguous-Instruction" if any of those rows is Ambiguous-Instruction else "Checker-Bug".
    Each entry: {"id": task_id, "reason": ..., "trajectories": sorted ids of the Exclude rows}. Sorted by id."""
    by_task = defaultdict(list)
    for row in rows:
        if row["action"] == "Exclude":
            by_task[row["task_id"]].append(row)
    result = []
    for task_id, excluded_rows in sorted(by_task.items()):
        reason = (
            "Ambiguous-Instruction"
            if any(row["audit_label"] == "Ambiguous-Instruction" for row in excluded_rows)
            else "Checker-Bug"
        )
        result.append({
            "id": task_id,
            "reason": reason,
            "trajectories": sorted(row["trajectory_id"] for row in excluded_rows),
        })
    return result


def label_stats(rows: list[dict]) -> list[dict]:
    n = len(rows)
    c = Counter(r["audit_label"] for r in rows)
    return [{"audit_label": l, "count": c[l], "share": round(c[l] / n, 4)} for l in AUDIT_LABELS]


def run_block1() -> dict:
    rules = load_yaml(CONFIG / "audit_rules.yaml")
    trajs = read_jsonl(CALIBRATION / "retail_60_trajectories.jsonl")
    tasks = load_tasks()
    rows = label_trajectories(trajs, tasks, rules)
    rows, adj, kappa = adjudicate(rows, read_csv(CALIBRATION / "peer_audit_6.csv"))
    excl = exclusions(rows)
    write_csv(REPORTS / "audit_60_trajectories.csv", rows, AUDIT_COLUMNS)
    write_csv(REPORTS / "audit_label_stats.csv", label_stats(rows), ["audit_label", "count", "share"])
    write_csv(REPORTS / "audit_adjudication.csv", adj,
              ["trajectory_id", "primary_label", "peer_label", "final_label", "rule"])
    write_json(REPORTS / "audit_exclusions.json", {"cohen_kappa_double_audit": round(kappa, 4), "exclusions": excl})
    dev = read_json_ids(SLICES / "retail_dev_task_ids.json")
    excluded = {e["id"] for e in excl}
    write_json(SLICES / "retail_dev_clean_task_ids.json",
               {"slice": "retail_dev_clean", "benchmark": "tau2-bench-retail", "derived_from": "retail_dev_task_ids.json",
                "excluded": sorted(excluded), "task_ids": [t for t in dev if t not in excluded]})
    return {"rows": rows, "kappa": kappa, "exclusions": excl}


def read_json_ids(path) -> list[str]:
    import json
    data = json.loads(path.read_text())
    return data["task_ids"] if isinstance(data, dict) else data
