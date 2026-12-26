"""Run native SkillGen on the fixed SearchQA, TriviaQA, HotpotQA or BIRD splits."""
from __future__ import annotations

import argparse
from collections import Counter
from decimal import Decimal
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import string

from models import SkillStatus, TaskInstance, TaskType
from benchmarks.bird import DEFAULT_DB_ROOT, database_path, resolve_sql_timeout

# SHA-256 of newline-joined item IDs, in the order used in the fixed run.
SPLIT_SPEC = {
    "train": (400, "cded018312f19f27e1da3e019931fb4d18fbbdbc4fd6d1651b5a52f29dedd268"),
    "val": (200, "d2913aff1ba10bd9a577e79c24121108218b30136c0d5a7002eed36133babafe"),
    "test": (1400, "7fca98256e96c837eee2612da9b9d29fb9d4e5cb908c751ca9bfdfd2d10ab6fb"),
}


BENCHMARK_NAMES = {"searchqa": "SearchQA", "triviaqa": "TriviaQA", "hotpotqa": "HotpotQA", "bird": "BIRD"}
FIXED_SPLITS = {
    "searchqa": SPLIT_SPEC,
    "triviaqa": {
        "train": (1600, "f465cbaea5820ac4a01a9d0f5d6dc6b71668a78bf21cf783c687e3f181ac3445"),
        "val": (200, "c2b8957c0814fc54e381821f2efb6af200bae1e26605304ca3bac7c10747176c"),
        "test": (1000, "34c26854b2b9348c90fb740675bf45562937c1525f5a770824474e0b6df6397c"),
    },
    "hotpotqa": {
        "train": (1600, "925adec60c7d1488b925b5c5facaaeb9b0f2d60b155928db809fde778433a6d9"),
        "val": (200, "9022dabfa5ddd7a7df3a32eee1a8abbab8963ea807013f257dbefb1250d3d82b"),
        "test": (1000, "7b81664c3206ab4a9d4e3bd274a7bbe7b7d09976c74918970a02ecbb463b7439"),
    },
    "bird": {
        "train": (834, "bf49ab424f7627116e654bb8719fdee322031a35da199aa04b6c370ae0c281b3"),
        "val": (200, "2b3ab585858e168cb05ab1cf2ce8ceb4ecd24a4ae2d375d89ba9d94a362b19d1"),
        "test": (500, "706fcd80ba2577502ed013f49f22ceac5071af0dbfe58adb6fe22ee030b2487f"),
    },
}


def load_splits(split_dir=None, benchmark="searchqa"):
    default_data = Path(__file__).resolve().parents[2] / "SkillOpt/data" / f"{benchmark}_split"
    data = Path(split_dir or os.environ.get(f"{benchmark.upper()}_SPLIT_DIR") or default_data)
    splits = {}
    required = ("question", "prompt", "SQL", "db_id") if benchmark == "bird" else ("question", "context")
    for split, (count, fingerprint) in FIXED_SPLITS[benchmark].items():
        path = data / split / "items.json"
        rows = json.loads(path.read_text(encoding="utf-8"))
        ids = [row["id"] for row in rows]
        if len(ids) != count or hashlib.sha256("\n".join(ids).encode()).hexdigest() != fingerprint:
            raise ValueError(f"{path} must contain the {count} fixed {BENCHMARK_NAMES[benchmark]} IDs in release order")
        for row in rows:
            if not all(isinstance(row.get(k), str) and row[k].strip() for k in required):
                raise ValueError(f"Missing required {BENCHMARK_NAMES[benchmark]} field in {split}/{row['id']}")
            if benchmark != "bird":
                answers = row.get("answers")
                if not isinstance(answers, list) or not answers or not all(isinstance(a, str) for a in answers):
                    raise ValueError(f"Invalid reference answers in {split}/{row['id']}")
        splits[split] = rows
    return splits


def sample_train_items(items, keep_ratio, seed):
    """Select once from the verified split, retaining the original order for induction."""
    if keep_ratio == 1.0:
        return items, None

    positions = list(range(len(items)))
    random.Random(seed).shuffle(positions)
    count = math.ceil(Decimal(str(keep_ratio)) * len(items))
    kept = set(positions[:count])
    selected = [item for i, item in enumerate(items) if i in kept]
    ids = [item["id"] for item in items]
    selected_ids = [item["id"] for item in selected]
    return selected, {
        "sampling_mode": "fixed_random", "train_keep_ratio": keep_ratio, "train_seed": seed,
        "original_count": len(ids), "selected_count": count, "skipped_count": len(ids) - count,
        "original_ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
        "selected_ids_sha256": hashlib.sha256("\n".join(selected_ids).encode()).hexdigest(),
        "selected_ids": selected_ids,
        "skipped_ids": [item_id for i, item_id in enumerate(ids) if i not in kept],
    }


def format_question(row):
    context = row["context"]
    if len(context) > 6000:
        kept = ""
        for passage in context.split("[DOC]"):
            with_passage = kept + "[DOC]" + passage if kept else passage
            if len(with_passage) > 6000:
                break
            kept = with_passage
        context = kept or (context[:6000] + "\n...[truncated]")
    return f"## Context\n{context}\n\n## Question\n{row['question']}"


def _answer_tokens(answer):
    text = "".join(c for c in answer.lower() if c not in string.punctuation)
    return re.sub(r"\b(a|an|the)\b", " ", text).split()


def score_response(response, answers):
    tags = re.findall(r"<answer>(.*?)</answer>", response, re.I | re.S)
    if tags:
        answer = tags[-1].strip()
    else:
        lines = response.strip().splitlines()
        answer = lines[-1].strip() if lines else ""
    pred = _answer_tokens(answer)
    em = best_f1 = 0.0
    for reference in answers:
        gold = _answer_tokens(reference)
        if pred == gold:
            em = best_f1 = 1.0
            break
        common = sum((Counter(pred) & Counter(gold)).values())
        if common:
            precision, recall = common / len(pred), common / len(gold)
            best_f1 = max(best_f1, 2 * precision * recall / (precision + recall))
    return {"em": em, "f1": best_f1, "predicted_answer": answer}


def instances(rows, benchmark="searchqa", db_root=DEFAULT_DB_ROOT):
    if benchmark == "bird":
        return [TaskInstance(
            instance_id=row["id"],
            input=row["prompt"],
            ground_truth=row["SQL"],
            metadata={"benchmark": "bird", "db_id": row["db_id"],
                      "db_path": str(database_path(Path(db_root), row["db_id"]))},
        ) for row in rows]
    return [TaskInstance(
        instance_id=row["id"],
        input=format_question(row),
        ground_truth=row["answers"],
        metadata={"benchmark": benchmark},
    ) for row in rows]


def test_metrics(result, expected_ids, benchmark="searchqa"):
    trajectories = result.trajectories
    if len(trajectories) != len(expected_ids) or {t.instance_id for t in trajectories} != expected_ids:
        raise ValueError(f"{BENCHMARK_NAMES[benchmark]} test trajectories do not match the fixed test IDs")
    n = len(expected_ids)
    grades = [t.metadata[f"{benchmark}_eval"] for t in trajectories if not t.metadata.get("agent_exception")]
    metrics = {"n": n, "agent_errors": n - len(grades)}
    if benchmark == "bird":
        metrics.update(ex=sum(g["ex"] for g in grades) / n,
                       sql_errors=sum(g["exec_status"] == "error" for g in grades),
                       sql_timeouts=sum(g["exec_status"] == "timeout" for g in grades))
    else:
        metrics.update(em=sum(g["em"] for g in grades) / n, f1=sum(g["f1"] for g in grades) / n)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=tuple(BENCHMARK_NAMES), default="searchqa")
    parser.add_argument("--split-dir", help="Directory with the materialized fixed splits")
    parser.add_argument("--db-root", type=Path, default=os.environ.get("BIRD_DB_ROOT", DEFAULT_DB_ROOT),
                        help="Root of the BIRD read-only SQLite databases")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--skill-repo", help="Test an existing SkillGen output directory (skip training)")
    parser.add_argument("--output", type=Path, help="New results directory (includes training artifacts for sampled runs and non-SearchQA tasks)")
    parser.add_argument("--resume-from", type=Path, help="Read-only source experiment root (BIRD)")
    parser.add_argument("--resume-round", type=int, choices=[2], help="Resume before round 2 refinement")
    parser.add_argument("--train-keep-ratio", type=float, default=1.0,
                        help="Fraction of train questions to answer before induction (default: all)")
    parser.add_argument("--train-seed", type=int, default=42, help="Seed for train subsampling only")
    parser.add_argument("--dev-early-stop", action="store_true", help="Evaluate candidate dev in ranked batches")
    parser.add_argument("--dev-order", choices=("hard-first", "easy-first"), default="hard-first")
    parser.add_argument("--dev-batch-size", type=int, default=4)
    parser.add_argument("--dev-early-accept", action="store_true",
                        help="Allow a certified pass to skip remaining candidate dev items")
    parser.add_argument("--check", action="store_true", help="Validate fixed data only, with no model calls")
    args = parser.parse_args()
    if not 0 < args.train_keep_ratio <= 1:
        parser.error("--train-keep-ratio must be in (0, 1]")
    if args.skill_repo and args.train_keep_ratio != 1:
        parser.error("--skill-repo skips training and cannot subsample train")
    if args.dev_batch_size < 1:
        parser.error("--dev-batch-size must be positive")
    if args.dev_early_accept and not args.dev_early_stop:
        parser.error("--dev-early-accept requires --dev-early-stop")
    if args.skill_repo and args.dev_early_stop:
        parser.error("--skill-repo skips training and has no candidate dev to evaluate")
    name = args.benchmark
    if (args.resume_from is None) != (args.resume_round is None):
        parser.error("--resume-from and --resume-round 2 must be specified together")
    if args.resume_from is not None:
        if name != "bird" or args.skill_repo or args.train_keep_ratio != 1 or args.dev_early_stop:
            parser.error("Round-2 resume only supports full-training BIRD with fixed dev")
        source = args.resume_from.resolve()
        trace = os.environ.get("LLM_TRACE_DIR")
        if args.output and args.output.resolve().is_relative_to(source):
            parser.error("Resume output must be outside the source run")
        if trace and (Path(trace).resolve().is_relative_to(source)
                      or (Path(trace).exists() and any(Path(trace).iterdir()))):
            parser.error("Use a fresh LLM_TRACE_DIR outside the source run")
    if args.dev_early_stop and name != "searchqa":
        parser.error("--dev-early-stop is currently implemented for SearchQA only")
    if name == "bird":
        try:
            bird_timeout = resolve_sql_timeout()
        except ValueError as exc:
            parser.error(str(exc))
    splits = load_splits(args.split_dir, name)
    if name == "bird":
        for db_id in sorted({row["db_id"] for split in splits.values() for row in split}):
            db = database_path(Path(args.db_root), db_id)
            if not db.is_file():
                parser.error(f"Missing BIRD database: {db}")
    train_items, sampling = sample_train_items(splits["train"], args.train_keep_ratio, args.train_seed)
    round_one = None
    if args.resume_from is not None:
        from pipeline import load_config
        from round_resume import load_round_one
        round_one = load_round_one(source, [x["id"] for x in train_items],
                                   [x["id"] for x in splits["val"]], load_config(args.config))
        print("Restored round 1; retained LLM tokens:", sum(r["total_tokens"] for r in round_one.usage))
    if args.check:
        print(BENCHMARK_NAMES[name] + ":", {split: len(rows) for split, rows in splits.items()})
        if sampling:
            print("Selected train:", len(train_items), "ID SHA-256:", sampling["selected_ids_sha256"])
        return
    if args.output is None:
        parser.error("--output is required for training or testing")
    args.output.mkdir(parents=True, exist_ok=False)

    import llm
    from artifacts import write_json, write_trajectories
    from eval_skill import load_skill, run_condition
    from logging_utils import configure_logging
    from pipeline import load_config, run_pipeline

    configure_logging()
    cfg = load_config(args.config)
    if args.skill_repo:
        skill = load_skill(args.skill_repo)
    else:
        from benchmarks.searchqa_dev import DevEarlyStop
        dev = DevEarlyStop(args.dev_order, args.dev_batch_size, args.dev_early_accept) if args.dev_early_stop else None
        if sampling:
            write_json(args.output / "train_sampling.json", {"benchmark": name, **sampling})
        skill = run_pipeline(
            instances(train_items, name, args.db_root), TaskType.BINARY,
            verification_instances=instances(splits["val"], name, args.db_root),
            config_path=args.config, dataset_id=name, task_name=BENCHMARK_NAMES[name],
            # Isolate sampled runs, keeping the original SearchQA output layout by default.
            output_root=args.output if sampling or name != "searchqa" else None,
            dev_early_stop=dev,
            round_one=round_one,
        )

    model_cfg = cfg["models"]
    model = model_cfg.get("verification_agent", model_cfg["default"])
    judge = model_cfg.get("verification_judge", model_cfg["default"])
    test = instances(splits["test"], name, args.db_root)
    expected_ids = {inst.instance_id for inst in test}
    workers = cfg["pipeline"].get("max_workers", 16)
    llm.reset_token_stats()
    with llm.stage_scope("test_baseline"):
        baseline = run_condition(test, TaskType.BINARY, model, judge, None, workers)
    write_trajectories(args.output / "baseline.jsonl", baseline.trajectories)
    baseline_metrics = test_metrics(baseline, expected_ids, name)
    deployed = bool(skill and skill.status != SkillStatus.DEPRECATED and (skill.body or "").strip())
    final_metrics = baseline_metrics
    if deployed:
        with llm.stage_scope("test_skill"):
            final = run_condition(test, TaskType.BINARY, model, judge, skill, workers,
                                  execute_scripts=bool(skill.scripts))
        write_trajectories(args.output / "skill.jsonl", final.trajectories)
        final_metrics = test_metrics(final, expected_ids, name)
    llm.dump_token_stats(args.output / "test_token_usage.json")
    summary = {"model": model, "skill_id": skill.skill_id if skill else None,
               "skill_deployed": deployed, "baseline": baseline_metrics, "final": final_metrics}
    if name != "searchqa":
        summary["benchmark"] = name
    if name == "bird":
        summary["bird_sql_timeout"] = bird_timeout
    write_json(args.output / "summary.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
