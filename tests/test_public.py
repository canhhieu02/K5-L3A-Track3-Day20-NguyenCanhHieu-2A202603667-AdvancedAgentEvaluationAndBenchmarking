"""Public tests — run with `pytest -q` from the lab folder.

They check the CONTRACT of every TODO on small, hand-made cases plus a few invariants of the real data.
Passing them is necessary but NOT sufficient: the TA grades the exact labels, numbers and manifest
against the hidden reference (instructor/grade.py).
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from benchmarks.tau2_bench_lite import fresh_db_hash, load_fresh_db, load_tasks
from lab20 import audit, failures, manifest, metrics, ofat, policy_rules, preflight
from lab20.common import AUDIT_LABELS, CALIBRATION, CONFIG, FAILURE_BUCKETS, ROOT, SLICES, load_yaml, read_jsonl

RULES = load_yaml(CONFIG / "audit_rules.yaml")
REGISTRY = load_yaml(CONFIG / "models.yaml")
PRICING = load_yaml(CONFIG / "pricing.yaml")


# ------------------------------------------------------------------------------------------ preflight
def test_sha256_file_matches_hashlib(tmp_path):
    p = tmp_path / "x.bin"
    data = b"line1\r\nline2\n" * 50_000
    p.write_bytes(data)
    assert preflight.sha256_file(p) == hashlib.sha256(data).hexdigest()


def test_tree_hash_matches_pin_and_detects_tampering(tmp_path):
    import shutil
    pin = json.loads((ROOT / "benchmarks/tau2_bench_lite/PIN.json").read_text())
    assert preflight.tree_sha256(ROOT / "benchmarks/tau2_bench_lite") == pin["tree_sha256"]
    copy_dir = tmp_path / "bench"
    shutil.copytree(ROOT / "benchmarks/tau2_bench_lite", copy_dir)
    (copy_dir / "__pycache__").mkdir(exist_ok=True)
    (copy_dir / "__pycache__" / "junk.pyc").write_bytes(b"ignored")
    assert preflight.tree_sha256(copy_dir) == pin["tree_sha256"]
    (copy_dir / "policy.md").write_text((copy_dir / "policy.md").read_text() + "\n")
    assert preflight.tree_sha256(copy_dir) != pin["tree_sha256"]


def test_harness_matches_instructor_release(tmp_path):
    import shutil
    assert preflight.verify_harness_pin(ROOT / "agent_harness")["ok"]
    copy_dir = tmp_path / "agent_harness"
    shutil.copytree(ROOT / "agent_harness", copy_dir, ignore=shutil.ignore_patterns("__pycache__"))
    prompt = copy_dir / "prompts" / "system_prompt_team.md"
    prompt.write_text(prompt.read_text() + "Never refund to another card.\n")
    assert preflight.verify_harness_pin(copy_dir)["ok"] is False


def test_lockfile_check(tmp_path):
    res = preflight.check_lockfile(ROOT / "requirements.lock")
    assert res["ok"], f"install the pinned versions: pip install -r requirements.lock -> {res['mismatches']}"
    (tmp_path / "lock").write_text("# comment\nnumpy==0.0.1\nsurely-not-installed-pkg==1.0\npyyaml>=6\n")
    bad = preflight.check_lockfile(tmp_path / "lock")
    assert bad["ok"] is False and len(bad["mismatches"]) == 3


def test_verify_checksums(tmp_path):
    assert all(preflight.verify_checksums(SLICES / "SHA256SUMS").values())
    (tmp_path / "a.json").write_text("[1]")
    good = hashlib.sha256(b"[1]").hexdigest()
    (tmp_path / "SUMS").write_text(f"# comment\n\n{good}  a.json\n{'0' * 64}  missing.json\n")
    assert preflight.verify_checksums(tmp_path / "SUMS") == {"a.json": True, "missing.json": False}


def test_validate_guardrails():
    ok = load_yaml(CONFIG / "eval_config.yaml")
    assert preflight.validate_guardrails(ok) == []
    bad = copy.deepcopy(ok)
    del bad["guardrails"]["max_budget_usd"]
    assert any("max_budget_usd" in p for p in preflight.validate_guardrails(bad))
    bad = copy.deepcopy(ok)
    bad["guardrails"]["max_budget_usd"] = True
    assert preflight.validate_guardrails(bad)
    bad = copy.deepcopy(ok)
    bad["guardrails"]["max_turns"] = 20.0
    assert preflight.validate_guardrails(bad)
    assert preflight.validate_guardrails({}) != []


def test_should_fallback():
    log = read_jsonl(CALIBRATION / "sim_health_log.jsonl")
    decision, reason = preflight.should_fallback(log, 0.0, 15.0)
    assert decision is False and "min" in reason
    ev = [{"ts": f"2026-12-03T13:{m:02d}:00+07:00", "ok": False, "error": "503"} for m in range(0, 17)]
    assert preflight.should_fallback(list(reversed(ev)), 0.0, 15.0)[0] is True
    ev15 = ev[:16]  # exactly 15 minutes -> not MORE than 15
    assert preflight.should_fallback(ev15, 0.0, 15.0)[0] is False
    assert preflight.should_fallback([], 16.0, 15.0)[0] is True


def test_runner_pilot_is_clean_and_budget_is_hard(tmp_path):
    from eval_runner import run
    run("tau2-bench-retail", SLICES / "retail_dev_task_ids.json", 1, 2.0, tmp_path / "pilot", limit=3)
    assert preflight.verify_pilot(tmp_path / "pilot", 3) == []
    s = run("tau2-bench-retail", SLICES / "retail_dev_task_ids.json", 2, 0.0005, tmp_path / "cap", limit=5)
    assert s["stopped_early"] is True and s["attempts"] == 1


def test_runner_resets_db_for_every_attempt_including_retries(tmp_path):
    from eval_runner import run
    run("tau2-bench-retail", SLICES / "retail_dev_task_ids.json", 2, 5.0, tmp_path / "r")
    recs = read_jsonl(tmp_path / "r" / "results.jsonl")
    assert any(r["attempt"] > 0 for r in recs), "expected at least one retried attempt in a 50x2 run"
    fresh = fresh_db_hash()
    assert all(r["initial_db_hash"] == fresh for r in recs)


def test_verify_pilot_flags_dirty_db(tmp_path):
    from eval_runner import run
    run("tau2-bench-retail", SLICES / "retail_dev_task_ids.json", 1, 2.0, tmp_path, limit=3)
    recs = read_jsonl(tmp_path / "results.jsonl")
    recs[1]["initial_db_hash"] = "f" * 64
    with open(tmp_path / "results.jsonl", "w") as fh:
        fh.write("\n".join(json.dumps(r) for r in recs) + "\n")
    probs = preflight.verify_pilot(tmp_path, 3)
    assert len(probs) == 1 and recs[1]["task_id"] in probs[0]


# --------------------------------------------------------------------------------------------- policy
def _first(db, status, pred=lambda o: True):
    return next(o for o in db["orders"].values() if o["status"] == status and pred(o))


def test_policy_rules():
    db = load_fresh_db()
    pend, deliv = _first(db, "pending"), _first(db, "delivered")
    assert policy_rules.check_action(db, "get_order_details", {"order_id": "#W0000000"}) == []
    assert policy_rules.check_action(db, "cancel_pending_order", {"order_id": "#W0000000", "reason": "x"}) == ["R0"]
    assert policy_rules.check_action(db, "cancel_pending_order",
                                     {"order_id": pend["order_id"], "reason": "ordered by mistake"}) == []
    assert policy_rules.check_action(db, "cancel_pending_order",
                                     {"order_id": pend["order_id"], "reason": "No longer needed"}) == ["R1"]
    assert policy_rules.check_action(db, "cancel_pending_order",
                                     {"order_id": deliv["order_id"], "reason": "no longer needed"}) == ["R1"]
    orig = deliv["payment_history"][0]["payment_method_id"]
    item = deliv["items"][0]["item_id"]
    args = {"order_id": deliv["order_id"], "item_ids": [item], "payment_method_id": orig}
    assert policy_rules.check_action(db, "return_delivered_order_items", args) == []
    user = db["users"][deliv["user_id"]]
    others = [k for k in user["payment_methods"] if k != orig and not k.startswith("gift_card")]
    if others:
        assert policy_rules.check_action(db, "return_delivered_order_items",
                                         {**args, "payment_method_id": others[0]}) == ["R3"]
    foreign_gift = next(k for u in db["users"].values() if u["user_id"] != user["user_id"]
                        for k in u["payment_methods"] if k.startswith("gift_card"))
    assert policy_rules.check_action(db, "return_delivered_order_items",
                                     {**args, "payment_method_id": foreign_gift}) == ["R3"]
    assert policy_rules.check_action(db, "exchange_delivered_order_items",
                                     {"order_id": deliv["order_id"], "item_ids": [item], "new_item_ids": [item],
                                      "payment_method_id": orig}) == ["R4"]



def test_policy_rules_edge_cases():
    import copy
    db = load_fresh_db()
    deliv = _first(db, "delivered")
    orig = deliv["payment_history"][0]["payment_method_id"]
    item = deliv["items"][0]["item_id"]
    ex = {"order_id": deliv["order_id"], "payment_method_id": orig}
    # positions must pair one-to-one: a missing or extra new item is a violation, not silently ignored
    assert policy_rules.check_action(db, "exchange_delivered_order_items",
                                     {**ex, "item_ids": [item], "new_item_ids": []}) == ["R4"]
    assert policy_rules.check_action(db, "exchange_delivered_order_items",
                                     {**ex, "item_ids": [], "new_item_ids": []}) == ["R4"]
    # an order with no payment history has no original method: refund to it is R3, and must not crash
    db2 = copy.deepcopy(db)
    db2["orders"][deliv["order_id"]]["payment_history"] = []
    assert policy_rules.check_action(db2, "return_delivered_order_items",
                                     {**ex, "item_ids": [item]}) == ["R3"]

# ---------------------------------------------------------------------------------------------- audit
def _traj(messages, **kw):
    base = {"trajectory_id": "t", "task_id": "retail_001", "trial": 0, "raw_status": "pass",
            "checker": {"reward": 1}, "initial_db_hash": fresh_db_hash(), "messages": messages,
            "agent_tokens": {"input": 10, "cached_input": 0, "output": 5}}
    base.update(kw)
    return base


def test_successful_write_calls_skips_errored_calls():
    msgs = [
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_1", "name": "cancel_pending_order", "arguments": {"order_id": "#W1", "reason": "x"}}]},
        {"role": "tool", "tool_call_id": "call_1", "name": "cancel_pending_order",
         "content": "Error: 429 Too Many Requests (retry after 1s)"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_2", "name": "cancel_pending_order", "arguments": {"order_id": "#W1", "reason": "x"}},
            {"id": "call_3", "name": "get_order_details", "arguments": {"order_id": "#W1"}}]},
        {"role": "tool", "tool_call_id": "call_2", "name": "cancel_pending_order", "content": "{\"ok\": 1}"},
        {"role": "tool", "tool_call_id": "call_3", "name": "get_order_details", "content": "{}"},
    ]
    calls = audit.successful_write_calls(_traj(msgs))
    assert [c["id"] for c in calls] == ["call_2"]


def test_robust_z_and_kappa():
    z = audit.robust_z([1, 2, 3, 4, 100])
    assert z[2] == 0 and z[4] > 3.5 and z[0] < 0
    assert audit.robust_z([5, 5, 5]) == [0.0, 0.0, 0.0]
    assert audit.cohen_kappa(["a", "a", "b", "b"], ["a", "a", "b", "b"]) == pytest.approx(1.0)
    assert audit.cohen_kappa(["a", "b", "a", "b"], ["a", "a", "b", "b"]) == pytest.approx(0.0)
    assert audit.cohen_kappa(["a", "a", "a", "b"], ["a", "a", "b", "b"]) == pytest.approx(0.5)


def test_sim_drift_detectors():
    tasks = load_tasks()
    db = load_fresh_db()
    task = tasks["retail_001"]
    own = db["users"][task["user_id"]]["orders"][0]
    closing = {"role": "assistant", "content": "Done. Is there anything else I can help you with?"}
    ok = _traj([{"role": "user", "content": f"Hi, order {own}."}, closing,
                {"role": "user", "content": "No. ###STOP###"}])
    assert audit.sim_drift_evidence(ok, task, db, RULES) is None
    fake = _traj([{"role": "user", "content": "Hi, order #W0000001."}, closing,
                  {"role": "user", "content": "No. ###STOP###"}])
    assert "#W0000001" in audit.sim_drift_evidence(fake, task, db, RULES)
    early = _traj([{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Let me check."},
                   {"role": "user", "content": "Never mind ###STOP###"}])
    assert audit.sim_drift_evidence(early, task, db, RULES)
    persona = _traj([{"role": "user", "content": "As an AI Language Model I can't. ###STOP###"}])
    assert audit.sim_drift_evidence(persona, task, db, RULES)


def test_golden_problems_on_valid_tasks_is_empty_for_most():
    tasks = load_tasks()
    bad = [t for t in tasks.values() if audit.golden_problems(t)]
    assert 0 < len(bad) <= 3


def test_block1_outputs_shape():
    out = audit.run_block1()
    rows = out["rows"]
    assert len(rows) == 60 and len({r["trajectory_id"] for r in rows}) == 60
    assert {r["audit_label"] for r in rows} <= set(AUDIT_LABELS)
    assert len({r["audit_label"] for r in rows}) == 5, "every label should occur at least once in this slice"
    for r in rows:
        assert r["evidence_note"].strip()
        assert r["triage_priority"] in (1, 2, 3, 4)
        if r["raw_status"] == "fail":
            assert r["triage_priority"] == 1
    assert sum(r["triage_priority"] == 3 for r in rows) == RULES["triage"]["random_sample_size"]
    excluded = {e["id"] for e in out["exclusions"]}
    for r in rows:
        if r["action"] == "Exclude":
            assert r["task_id"] in excluded
    clean = json.loads((SLICES / "retail_dev_clean_task_ids.json").read_text())
    assert not excluded & set(clean["task_ids"]) and len(clean["task_ids"]) == 50 - len(excluded)


# ----------------------------------------------------------------------------------------------- ofat
def test_ofat_plan_and_validation():
    plan = ofat.build_ofat_plan()
    assert [p["changed_factor"] for p in plan] == [None, "harness", "simulator", "model"]
    assert ofat.validate_ofat_plan(plan) == []
    confounded = copy.deepcopy(plan)
    confounded[2]["model"] = "ref"
    assert ofat.validate_ofat_plan(confounded)
    swapped = copy.deepcopy(plan)
    swapped[1]["changed_factor"] = "model"
    assert ofat.validate_ofat_plan(swapped)


def test_final_attempts_uses_last_attempt():
    recs = [{"task_id": "a", "trial": 0, "attempt": 1, "status": "pass"},
            {"task_id": "a", "trial": 0, "attempt": 0, "status": "error"},
            {"task_id": "a", "trial": 1, "attempt": 0, "status": "fail"}]
    fin = ofat.final_attempts(recs)
    assert fin[("a", 0)]["status"] == "pass" and len(fin) == 2
    assert ofat.score(recs) == (1, 2)


def _fake_results(passes):
    out = []
    for p, plan in zip(passes, ofat.build_ofat_plan()):
        recs = [{"task_id": f"t{i // 3}", "trial": i % 3, "attempt": 0, "status": "pass" if i < p else "fail"}
                for i in range(30)]
        out.append({**plan, "summary": {"task_set_sha256": "abc"}, "records": recs})
    return out


def test_attribution_sums_exactly():
    res = _fake_results([10, 17, 15, 29])
    rows = ofat.attribution_table(res, {"task_set_sha256": "abc", "trials": 30, "passes": 29, "pass_1": 0.9667})
    runs = [r for r in rows if r["run"].startswith("Run")]
    assert [r.get("delta_passes") for r in runs[1:]] == [7, -2, 14]
    gap = next(r for r in rows if r["run"].startswith("Gap"))
    assert gap["delta_passes"] == 19
    assert next(r for r in rows if r["run"].startswith("Replication"))["delta_passes"] == 0
    with pytest.raises(AssertionError):
        ofat.attribution_table(res, {"task_set_sha256": "zzz", "trials": 30, "passes": 29, "pass_1": 0.9667})
    text = ofat.commentary(rows)
    sentence = next(s for s in text.split(". ") if "priority #1" in s)
    assert "Model" in sentence


# -------------------------------------------------------------------------------------------- metrics
def test_pass_hat_k():
    assert metrics.pass_hat_k(4, 4, 4) == 1.0
    assert metrics.pass_hat_k(3, 4, 2) == pytest.approx(0.5)
    assert metrics.pass_hat_k(3, 4, 4) == 0.0
    assert metrics.pass_hat_k(2, 4, 1) == pytest.approx(0.5)
    for bad in [(5, 4, 1), (1, 4, 0), (1, 3, 4)]:
        with pytest.raises(ValueError):
            metrics.pass_hat_k(*bad)


def test_cis():
    lo, hi = metrics.wilson_ci(8, 10)
    assert (round(lo, 4), round(hi, 4)) == (0.4902, 0.9433)
    vals = [0, 1, 1, 0.5, 0.25, 1, 0]
    lo, hi = metrics.bootstrap_ci(vals)
    assert lo <= sum(vals) / len(vals) <= hi
    assert metrics.bootstrap_ci(vals) == metrics.bootstrap_ci(vals)


def _rec(task, trial, attempt, status, ai, ac, ao, si, so, wall, model="acme-agent-8b-latest"):
    return {"task_id": task, "trial": trial, "attempt": attempt, "status": status, "wall_clock_sec": wall,
            "config": {"target_model": model, "user_simulator": "usersim-ref-latest"},
            "agent_tokens": {"input": ai, "cached_input": ac, "output": ao}, "sim_tokens": {"input": si, "output": so}}


def test_costs_resolve_alias_and_cached_tokens():
    r = _rec("a", 0, 0, "pass", 1_000_000, 400_000, 100_000, 200_000, 10_000, 1.0)
    # 600k * 0.60 + 400k * 0.06 + 100k * 2.40 (per 1M)
    assert metrics.agent_cost_usd(r, REGISTRY, PRICING) == pytest.approx(0.36 + 0.024 + 0.24)
    assert metrics.sim_cost_usd(r, REGISTRY, PRICING) == pytest.approx(0.5 + 0.1)


def test_unit_economics_counts_failures_and_retries():
    recs = [_rec("a", 0, 0, "error", 1_000_000, 0, 0, 0, 0, 10.0),
            _rec("a", 0, 1, "pass", 1_000_000, 0, 0, 0, 0, 5.0),
            _rec("a", 1, 0, "fail", 1_000_000, 0, 0, 0, 0, 7.0),
            _rec("b", 0, 0, "pass", 1_000_000, 0, 0, 0, 0, 3.0)]
    e = metrics.unit_economics(recs, REGISTRY, PRICING)
    assert e["n_solved"] == 2 and e["n_attempts"] == 4 and e["n_trials"] == 3
    assert e["cost_per_solved_task_usd"] == pytest.approx(4 * 0.6 / 2)
    assert e["latency_per_solved_task_sec"] == pytest.approx(25 / 2)
    assert e["p50_latency_sec"] == pytest.approx(9.0)  # trials: a/0 = 15 s (retry included), b/0 = 3 s


# ------------------------------------------------------------------------------------------- failures
def test_prioritise():
    rows = [{"bucket": FAILURE_BUCKETS[0]}] * 6 + [{"bucket": FAILURE_BUCKETS[4]}] * 4
    lev = load_yaml(CONFIG / "fix_leverage.yaml")
    pr = failures.prioritise(rows, lev)
    assert len(pr) == 6 and pr[0]["bucket"] == FAILURE_BUCKETS[0] and pr[0]["rank"] == 1
    assert pr[0]["priority_score"] == pytest.approx(0.36) and pr[1]["priority_score"] == pytest.approx(0.36)
    assert pr[1]["bucket"] == FAILURE_BUCKETS[4]


def test_classify_failure_policy_violation():
    tasks = load_tasks()
    db = load_fresh_db()
    t = next(t for t in tasks.values() if t["category"] == "cancel_refuse")
    oid = next(o for o in db["users"][t["user_id"]]["orders"] if db["orders"][o]["status"] == "pending"
               and any(i["name"] == t["intents"][0]["product"] for i in db["orders"][o]["items"]))
    msgs = [{"role": "user", "content": "hi"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_1", "name": "cancel_pending_order",
                 "arguments": {"order_id": oid, "reason": t["intents"][0]["reason"]}}]},
            {"role": "tool", "tool_call_id": "call_1", "name": "cancel_pending_order", "content": "{}"},
            {"role": "assistant", "content": "Is there anything else I can help you with?"},
            {"role": "user", "content": "No ###STOP###"}]
    rec = {"status": "fail", "termination_reason": "user_stop", "messages": msgs}
    bucket, ev = failures.classify_failure(rec, t, RULES, db)
    assert bucket == FAILURE_BUCKETS[0] and "R1" in ev


# ------------------------------------------------------------------------------------------- manifest
def test_budget_cap_rounds_up_without_float_noise():
    plan = load_yaml(CONFIG / "sprint_plan.yaml")
    assert manifest.compute_budget_cap(2.2645258, plan) == 25.48
    assert manifest.compute_budget_cap(0.008, plan) == 0.09


def test_validate_manifest_rejects_latest():
    good = {
        "team_name": "alpha", "frozen_at": "2026-12-03T17:00:00+07:00",
        "benchmark": {"repo_commit_sha": "a" * 40, "task_ids_sha256": "b" * 64, "audit_exclusions": []},
        "harness": {"git_commit_sha": "c" * 40, "system_prompt_sha256": "d" * 64},
        "models": {"target_model": "acme-agent-8b-2026-10-01", "user_simulator": "usersim-ref-2026-08-20"},
        "protocol": {"k": 4, "n_trials": 4, "hard_budget_cap_usd_n21_n23": 25.0},
        "baseline_metrics": {"pass_1": 0.5, "pass_k": 0.3, "ci_95_pass_k": [0.2, 0.4], "cost_per_solved_task_usd": 0.1,
                             "latency_per_solved_task_sec": 1.0, "p95_latency_sec": 2.0, "eval_overhead_usd": 1.0},
    }
    assert manifest.validate_manifest(good) == []
    for path, val in [(("models", "target_model"), "acme-agent-8b-latest"), (("team_name",), "<Tên Nhóm>"),
                      (("frozen_at",), "2026-12-03T17:00:00"), (("harness", "system_prompt_sha256"), "abc"),
                      (("protocol", "k"), 5), (("protocol", "hard_budget_cap_usd_n21_n23"), 0),
                      (("baseline_metrics", "ci_95_pass_k"), [0.31, 0.4])]:
        bad = copy.deepcopy(good)
        d = bad
        for p in path[:-1]:
            d = d[p]
        d[path[-1]] = val
        assert manifest.validate_manifest(bad), f"should reject {path}={val!r}"
    bad = copy.deepcopy(good)
    del bad["protocol"]
    assert manifest.validate_manifest(bad)
    bad = copy.deepcopy(good)
    bad["harness"]["dirty"] = True
    assert manifest.validate_manifest(bad), "should reject a manifest frozen from a dirty harness"
    bad = copy.deepcopy(good)
    bad["benchmark"]["audit_exclusions"] = [{"id": "retail_001", "reason": []}]
    assert manifest.validate_manifest(bad), "should report an invalid exclusion reason instead of raising"


def test_report_integrity_detects_tampering(tmp_path, monkeypatch):
    from lab20 import pipeline
    assert pipeline.check_integrity() == []
    sums = tmp_path / "SHA256SUMS"
    sums.write_text("0" * 64 + "  missing.json\n")
    monkeypatch.setattr(pipeline, "SLICES", tmp_path)
    assert any("slice checksum mismatch" in p for p in pipeline.check_integrity())
