"""Block 3.4 — build, validate and freeze baseline_manifest.yaml (Gate 4)."""
from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
from datetime import datetime, timedelta, timezone
from numbers import Real
from pathlib import Path

import yaml

from .common import BENCH_DIR, CONFIG, HARNESS_DIR, ROOT, SLICES, load_yaml
from .preflight import (check_lockfile, sha256_file, tree_sha256, verify_checksums, verify_harness_pin,
                        verify_pin)

SHA1_RE = re.compile(r"^[0-9a-f]{40}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
ICT = timezone(timedelta(hours=7))


def harness_commit_sha(path: Path = HARNESS_DIR) -> dict:
    """Commit SHA of the team harness.
    * inside a git work tree whose top level is this lab folder: ``git rev-parse HEAD`` + ``dirty`` =
      (``git status --porcelain -- <path>`` non-empty), source "git";
    * otherwise (e.g. a zip hand-out, or the lab unpacked inside some unrelated outer repository whose HEAD says
      nothing about this harness): sha1 of the tree_sha256 string of the harness folder, source "content-sha1",
      dirty False.
    Return {"sha": 40-hex, "source": ..., "dirty": bool}."""
    try:
        top = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=path, capture_output=True, text=True,
                             check=True).stdout.strip()
        if Path(top).resolve() != ROOT.resolve():
            raise subprocess.CalledProcessError(1, "git")
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=path, capture_output=True, text=True,
                             check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "."], cwd=path, capture_output=True,
                               text=True, check=True).stdout.strip() != ""
        if SHA1_RE.match(sha):
            return {"sha": sha, "source": "git", "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        pass
    return {"sha": hashlib.sha1(tree_sha256(path).encode()).hexdigest(), "source": "content-sha1", "dirty": False}


def compute_budget_cap(full_run_cost_usd: float, sprint_plan: dict) -> float:
    """Hard budget cap for N21-N23 = full_run_cost x (sum of sprint full_runs + regression_runs) x (1 + safety_margin),
    rounded UP to the next cent (beware float noise: round to 6 decimals before the ceiling)."""
    sprints = sprint_plan["sprints"]
    run_count = sum(sprint["full_runs"] for sprint in sprints.values()) + sprint_plan["regression_runs"]
    raw_cap = round(full_run_cost_usd * run_count * (1 + sprint_plan["safety_margin"]), 6)
    return math.ceil(raw_cap * 100) / 100


def build_manifest(team_name: str, baseline: dict, exclusions: list[dict], k: int, n_trials: int,
                   harness: str = "team", simulator: str = "ref", model: str = "team",
                   frozen_at: str | None = None) -> dict:
    """Assemble the manifest following the template in the lab guide (same keys, same order).

    * benchmark.repo_commit_sha  <- PIN.json commit_sha (only if the tree hash still matches PIN.json, else raise)
    * benchmark.task_ids_sha256  <- sha256 of the ORIGINAL slices/retail_dev_task_ids.json (must match SHA256SUMS)
    * benchmark.total_tasks      <- number of ids in that file; also add evaluated_tasks (after exclusions)
    * harness.git_commit_sha     <- harness_commit_sha() (the team's own commit) + sha_source + dirty
    * harness.release_sha / release_tree_match <- agent_harness/PIN.json and verify_harness_pin(HARNESS_DIR)
    * harness.system_prompt_sha256 <- sha256 of the prompt file of the harness used for the baseline
    * models.*                   <- SNAPSHOT ids (never aliases) + params from config/models.yaml
    * protocol.hard_budget_cap_usd_n21_n23 <- compute_budget_cap(baseline full_run_cost_usd, sprint_plan)
    * baseline_metrics           <- rounded: rates 4 d.p., USD 4 d.p., seconds 2 d.p.
    * environment                <- python version, requirements.lock sha256 and the INSTALLED versions
                                    (check_lockfile); refuse to build if the lockfile check fails
    """
    registry = load_yaml(CONFIG / "models.yaml")
    guard = load_yaml(CONFIG / "eval_config.yaml")["guardrails"]
    pin = json.loads((BENCH_DIR / "PIN.json").read_text())
    rel = baseline["reliability"]
    econ = baseline["economics"]
    benchmark_pin = verify_pin(BENCH_DIR)
    if not benchmark_pin["ok"]:
        raise ValueError("benchmark tree does not match benchmarks/tau2_bench_lite/PIN.json")

    original_slice = SLICES / "retail_dev_task_ids.json"
    checksum_results = verify_checksums(SLICES / "SHA256SUMS")
    if not checksum_results.get(original_slice.name, False):
        raise ValueError("original retail_dev task IDs do not match slices/SHA256SUMS")
    task_ids = json.loads(original_slice.read_text(encoding="utf-8"))["task_ids"]
    task_id_set = set(task_ids)
    exclusion_ids = [entry["id"] for entry in exclusions]
    if len(task_id_set) != len(task_ids) or any(task_id not in task_id_set for task_id in exclusion_ids):
        raise ValueError("audit exclusions must be unique task IDs from the original retail_dev slice")

    harness_pin = verify_harness_pin(HARNESS_DIR)
    harness_info = harness_commit_sha(HARNESS_DIR)
    prompt_path = ROOT / registry["harnesses"][harness]["system_prompt"]
    target = registry["targets"][model]
    user_simulator = registry["simulators"][simulator]
    lockfile = ROOT / "requirements.lock"
    environment = check_lockfile(lockfile)
    if not environment["ok"]:
        raise ValueError("requirements.lock check failed: " + "; ".join(environment["mismatches"]))

    guardrails = guard
    frozen_time = frozen_at or datetime.now(ICT).isoformat(timespec="seconds")
    return {
        "team_name": team_name,
        "frozen_at": frozen_time,
        "benchmark": {
            "name": "tau2-bench-retail",
            "repo_commit_sha": pin["commit_sha"],
            "tree_sha256": benchmark_pin["computed_tree_sha256"],
            "task_ids_sha256": sha256_file(original_slice),
            "total_tasks": len(task_ids),
            "evaluated_tasks": len(task_ids) - len(set(exclusion_ids)),
            "audit_exclusions": exclusions,
        },
        "harness": {
            "git_commit_sha": harness_info["sha"],
            "sha_source": harness_info["source"],
            "dirty": harness_info["dirty"],
            "release": json.loads((HARNESS_DIR / "PIN.json").read_text(encoding="utf-8"))["release"],
            "release_sha": harness_pin["release_sha"],
            "release_tree_match": harness_pin["ok"],
            "system_prompt_sha256": sha256_file(prompt_path),
        },
        "models": {
            "target_model": target["snapshot"],
            "target_params": target["params"],
            "user_simulator": user_simulator["snapshot"],
            "simulator_params": user_simulator["params"],
        },
        "protocol": {
            "k": k,
            "n_trials": n_trials,
            "hard_budget_cap_usd_n21_n23": compute_budget_cap(econ["full_run_cost_usd"],
                                                               load_yaml(CONFIG / "sprint_plan.yaml")),
            "seed": load_yaml(CONFIG / "eval_config.yaml")["seed"],
            **guardrails,
        },
        "baseline_metrics": {
            "pass_1": round(rel["pass_1"], 4),
            "pass_k": round(rel["pass_k"], 4),
            "ci_95_pass_k": [round(value, 4) for value in rel["pass_k_bootstrap_ci"]],
            "pass_1_wilson_ci": [round(value, 4) for value in rel["pass_1_wilson_ci"]],
            "cost_per_solved_task_usd": round(econ["cost_per_solved_task_usd"], 4),
            "latency_per_solved_task_sec": round(econ["latency_per_solved_task_sec"], 2),
            "p95_latency_sec": round(econ["p95_latency_sec"], 2),
            "eval_overhead_usd": round(econ["eval_overhead_usd"], 4),
        },
        "environment": {
            "python": environment["python"],
            "requirements_lock_sha256": sha256_file(lockfile),
            "installed_packages": environment["packages"],
        },
    }


def validate_manifest(m: dict) -> list[str]:
    """Gate 4 checks. Return problems (empty == OK):
      * team_name set and not a template placeholder (contains '<' or '>');
      * frozen_at parses as ISO-8601 WITH a timezone offset;
      * benchmark.repo_commit_sha and harness.git_commit_sha are 40 lowercase hex;
        benchmark.task_ids_sha256 and harness.system_prompt_sha256 are 64 lowercase hex;
      * models.target_model / models.user_simulator present and contain neither 'latest' nor 'preview';
      * protocol: 1 <= k <= n_trials (ints) and hard_budget_cap_usd_n21_n23 > 0;
      * baseline_metrics: pass_1, pass_k in [0, 1]; ci_95_pass_k = [lo, hi] with lo <= pass_k <= hi;
        cost/latency/overhead values >= 0;
      * every audit_exclusions entry has id and reason in {Ambiguous-Instruction, Checker-Bug}.
      * harness.dirty is not True: a manifest frozen from uncommitted harness changes is not reproducible.
    """
    problems = []

    def section(name: str) -> dict:
        value = m.get(name) if isinstance(m, dict) else None
        if not isinstance(value, dict):
            problems.append(f"{name} must be a mapping")
            return {}
        return value

    if not isinstance(m, dict):
        return ["manifest must be a mapping"]

    team_name = m.get("team_name")
    if not isinstance(team_name, str) or not team_name.strip() or "<" in team_name or ">" in team_name:
        problems.append("team_name must be set and must not be a template placeholder")

    frozen_at = m.get("frozen_at")
    try:
        parsed_time = datetime.fromisoformat(frozen_at) if isinstance(frozen_at, str) else None
        if parsed_time is None or parsed_time.utcoffset() is None:
            problems.append("frozen_at must be ISO-8601 with a timezone offset")
    except ValueError:
        problems.append("frozen_at must be ISO-8601 with a timezone offset")

    benchmark = section("benchmark")
    harness = section("harness")
    models = section("models")
    protocol = section("protocol")
    metrics = section("baseline_metrics")

    for path, value, pattern in (
        ("benchmark.repo_commit_sha", benchmark.get("repo_commit_sha"), SHA1_RE),
        ("harness.git_commit_sha", harness.get("git_commit_sha"), SHA1_RE),
        ("benchmark.task_ids_sha256", benchmark.get("task_ids_sha256"), SHA256_RE),
        ("harness.system_prompt_sha256", harness.get("system_prompt_sha256"), SHA256_RE),
    ):
        if not isinstance(value, str) or not pattern.fullmatch(value):
            problems.append(f"{path} must be lowercase hexadecimal with the required length")

    for name in ("target_model", "user_simulator"):
        model_id = models.get(name)
        if not isinstance(model_id, str) or not model_id.strip() or any(
                marker in model_id.lower() for marker in ("latest", "preview")):
            problems.append(f"models.{name} must be a fixed snapshot ID, not latest/preview")

    k, n_trials = protocol.get("k"), protocol.get("n_trials")
    if (not isinstance(k, int) or isinstance(k, bool) or not isinstance(n_trials, int)
            or isinstance(n_trials, bool) or not 1 <= k <= n_trials):
        problems.append("protocol must have integer values satisfying 1 <= k <= n_trials")
    cap = protocol.get("hard_budget_cap_usd_n21_n23")
    if not isinstance(cap, Real) or isinstance(cap, bool) or not math.isfinite(cap) or cap <= 0:
        problems.append("protocol.hard_budget_cap_usd_n21_n23 must be positive")

    pass_1, pass_k = metrics.get("pass_1"), metrics.get("pass_k")
    for name, value in (("pass_1", pass_1), ("pass_k", pass_k)):
        if not isinstance(value, Real) or isinstance(value, bool) or not math.isfinite(value) or not 0 <= value <= 1:
            problems.append(f"baseline_metrics.{name} must be between 0 and 1")
    ci = metrics.get("ci_95_pass_k")
    if (not isinstance(ci, (list, tuple)) or len(ci) != 2
            or any(not isinstance(value, Real) or isinstance(value, bool) or not math.isfinite(value)
                   for value in ci)
            or ci[0] > ci[1] or not isinstance(pass_k, Real) or not ci[0] <= pass_k <= ci[1]):
        problems.append("baseline_metrics.ci_95_pass_k must contain lo <= pass_k <= hi")
    for name in ("cost_per_solved_task_usd", "latency_per_solved_task_sec", "p95_latency_sec",
                 "eval_overhead_usd"):
        value = metrics.get(name)
        if not isinstance(value, Real) or isinstance(value, bool) or not math.isfinite(value) or value < 0:
            problems.append(f"baseline_metrics.{name} must be non-negative")

    exclusions = benchmark.get("audit_exclusions")
    allowed_reasons = {"Ambiguous-Instruction", "Checker-Bug"}
    if not isinstance(exclusions, list):
        problems.append("benchmark.audit_exclusions must be a list")
    else:
        for index, entry in enumerate(exclusions):
            if (not isinstance(entry, dict) or not isinstance(entry.get("id"), str) or not entry["id"].strip()
                    or not isinstance(entry.get("reason"), str) or entry["reason"] not in allowed_reasons):
                problems.append(f"benchmark.audit_exclusions[{index}] needs an id and an allowed reason")
    if harness.get("dirty") is True:
        problems.append("harness.dirty must not be true")

    return problems


def write_manifest(m: dict, path: Path) -> None:
    problems = validate_manifest(m)
    if problems:
        raise ValueError("manifest invalid:\n - " + "\n - ".join(problems))
    path.write_text("# Frozen baseline contract — Milestone C-M1. Do NOT edit by hand after the freeze.\n"
                    + yaml.safe_dump(m, sort_keys=False, allow_unicode=True), encoding="utf-8")
