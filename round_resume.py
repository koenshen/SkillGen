"""Read-only reconstruction of a completed first round of fixed-split BIRD."""
from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from agents.induction import load_analysis
from artifacts import _trajectory_from_dict, load_trajectories
from effectiveness import _required_gain
from models import (CandidateSkill, CaseAnalysis, EffectivenessResult, SkillAnalysis,
                    Trajectory, VerificationFeedback)


@dataclass
class RoundOne:
    source: Path
    trajectories: list[Trajectory]
    analysis: SkillAnalysis
    dev: list[Trajectory]
    candidate: CandidateSkill
    feedback: VerificationFeedback
    usage: list[dict]


def _records(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def _prefix_usage(root, analysis, targets, candidate, feedback, model):
    """Count completed chat replies only, including the old threaded analyst stage."""
    seen = set()
    totals = defaultdict(Counter)
    answers = {stage: Counter(t.final_output for t in batch
                              if not t.metadata.get("agent_exception"))
               for stage, batch in targets.items()}
    # One summary per trajectory, one contextual abstract, then clusters and pairs.
    expected = {
        ("induction", "chat"): analysis.n_total,
        ("induction", "chat_json"): (1 + len(analysis.failure_clusters)
                                      + len(analysis.success_clusters) + len(analysis.contrastive_pairs)),
        ("generation", "chat_json"): 2,
        ("unknown", "chat_json"): len(feedback.case_analyses),
        ("verification_r1", "chat_json"): 1,
    }
    synthesis = None
    for role in ("target", "optimizer"):
        for rec in _records(root / "traces" / f"{role}.jsonl"):
            stage = rec["stage"]
            # A later round also has "unknown" records. Stop at the first boundary
            # in each append-only stream, never import a complete run's ledger.
            if stage in {"refinement_r2", "verification_r2", "test_baseline", "test_skill"}:
                break
            if not rec["call_id"] or rec["call_id"] in seen:
                raise ValueError("Missing or duplicate trace call_id")
            seen.add(rec["call_id"])
            if rec["role"] != role or rec["method"] != "SkillGen" or rec["request"]["model"] != model:
                raise ValueError("Trace does not match the source run")
            if role == "target":
                if stage not in answers:
                    raise ValueError(f"Unexpected target stage: {stage}")
                kind = "chat_multi_turn"
                if rec["response"]["content"] is not None:
                    answers[stage][rec["response"]["content"]] -= 1
            else:
                kind = "chat_json" if rec["request"].get("response_format") else "chat"
                if (stage, kind) not in expected:
                    raise ValueError(f"Unexpected optimizer stage: {stage}")
                if stage == "verification_r1":
                    synthesis = rec
            u = rec.get("usage") or {}
            cell = totals[stage, kind]
            for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
                if type(u.get(field)) is not int or u[field] < 0:
                    raise ValueError(f"Missing or invalid {field} in {stage}")
                cell[field] += u[field]
            if u["total_tokens"] != u["prompt_tokens"] + u["completion_tokens"]:
                raise ValueError(f"Inconsistent token counts in {stage}")
            cell["calls"] += 1

    if any(any(counts.values()) for counts in answers.values()):
        raise ValueError("Target trace does not match saved trajectories")
    for key, count in expected.items():
        if totals[key]["calls"] < count:
            raise ValueError(f"Incomplete optimizer trace: {key}")
    if (candidate.body not in synthesis["request"]["messages"][-1]["content"]
            or json.loads(synthesis["response"]["content"]) != json.loads(feedback.revision_guidance)):
        raise ValueError("Optimizer trace does not match the candidate and feedback")
    return [dict(model=model, stage=stage, call_type=kind, **cell)
            for (stage, kind), cell in sorted(totals.items()) if cell]


def load_round_one(root: Path, train_ids, dev_ids, cfg: dict) -> RoundOne:
    """Restore from an experiment root without consulting any paths embedded in it."""
    root = root.resolve(strict=True)
    runs = list((root / "test/artifacts/runs").glob("*/run_metadata.json"))
    if len(runs) != 1:
        raise ValueError("Expected exactly one SkillGen run under test/artifacts/runs")
    run = runs[0].parent
    meta = json.loads(runs[0].read_text())
    if (meta["dataset_id"] != "bird" or meta["task_type"] != "binary"
            or meta["models"] != cfg["models"] or meta["llm"] != cfg["llm"]
            or cfg["pipeline"]["max_refine_rounds"] < 2
            or any(meta["pipeline"][k] != cfg["pipeline"][k]
                   for k in ("max_refine_rounds", "baseline_runs_per_instance", "max_workers"))
            or cfg["generation"].get("generate_scripts") or cfg["router"].get("enabled")
            or any(os.environ.get(k) != meta["request_overrides"].get(k) for k in
                   ("SKILLOPT_WORKERS", "OPTIMIZER_OPENAI_COMPATIBLE_MAX_TOKENS",
                    "TARGET_OPENAI_COMPATIBLE_MAX_TOKENS"))):
        raise ValueError("Incompatible BIRD run, model or request configuration")
    if json.loads((run / "checkpoint.json").read_text())["stage"] != "analysis_done":
        raise ValueError("Induction checkpoint is incomplete")
    train = load_trajectories(run)
    analysis = load_analysis(run / "analysis")
    dev = [_trajectory_from_dict(row) for row in _records(run / "dev_baseline.jsonl")]
    if ([t.instance_id for t in train] != train_ids or [t.instance_id for t in dev] != dev_ids
            or analysis.dataset_id != "bird"
            or analysis.n_total + analysis.metadata.get("moderation_skip_count", 0) != len(train_ids)
            or meta["n_instances"] != len(train_ids)):
        raise ValueError("Checkpoint does not match the fixed BIRD splits")

    folder = run / "verification/round_1"
    summary = json.loads((folder / "verification_summary.json").read_text())
    notes = json.loads((folder / "verification_case_analyses.json").read_text())
    candidates = list((root / "test/candidates").glob("*_gen.json"))
    if len(candidates) != 1:
        raise ValueError("Expected one original round-1 candidate")
    candidate = CandidateSkill(**json.loads(candidates[0].read_text()))
    if (candidate.analysis_id != analysis.analysis_id or candidate.candidate_id != summary["skill_id"]
            or not candidate.body.strip() or notes["round_idx"] != 0 or not notes["revision_guidance"]):
        raise ValueError("Mismatched or incomplete first-round candidate and feedback")

    failures = [t.instance_id for t in dev if not t.success]
    guard = [t.instance_id for t in dev if t.success]
    measured = [_trajectory_from_dict(row) for row in _records(folder / "verification_with_skill.jsonl")]
    baseline = [_trajectory_from_dict(row) for row in _records(folder / "verification_baseline.jsonl")]
    cache = {t.instance_id: t for t in dev}
    if (summary["target_failure_ids"] != failures or summary["boundary_success_ids"] != guard
            or baseline != [cache[i] for i in failures + guard]
            or any(t.agent_config.get("skill_id") != candidate.candidate_id
                   for t in measured if not t.metadata.get("agent_exception"))
            or [t.instance_id for t in measured] != failures + guard):
        raise ValueError("Inconsistent round-1 validation IDs or baseline cache")
    eff = EffectivenessResult(n_target=len(failures), n_boundary=len(guard), **summary["result"])
    cases = [CaseAnalysis(**item) for item in notes["case_analyses"]]
    gate = cfg["verification"]
    threshold = _required_gain(len(dev), gate["min_net_gain_abs"], gate["min_net_gain_rel"])
    if (eff.passed or eff.paired_n != len(dev) or eff.net_gain >= threshold
            or not eff.diagnostic_summary or not cases
            or eff.net_gain != sum(bool(t.success) for t in measured) - len(guard)
            or [x.instance_id for x in cases] != [x["instance_id"] for x in eff.cases]):
        raise ValueError("Round 1 is incomplete, inconsistent or already passed")
    feedback = VerificationFeedback(effectiveness=eff, round_idx=0, case_analyses=cases,
                                    revision_guidance=notes["revision_guidance"])
    targets = {"baseline": train, "dev_baseline": dev, "verification_r1": measured}
    usage = _prefix_usage(root, analysis, targets, candidate, feedback, cfg["models"]["default"])
    return RoundOne(root, train, analysis, dev, candidate, feedback, usage)
