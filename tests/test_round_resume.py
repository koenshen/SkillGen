"""Offline BIRD round-2 recovery. No provider credentials or datasets required."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import call, patch

import llm
import pipeline
from benchmarks import searchqa
from models import SkillAnalysis


def reply(content, finish="stop"):
    message = SimpleNamespace(content=content, tool_calls=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=finish)],
                           usage=SimpleNamespace(prompt_tokens=4, completion_tokens=2, total_tokens=6))


class RefinementLimits(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, clear=True))
        self.client = self.enterContext(patch.object(llm, "_get_router_client")).return_value
        self.request = self.client.with_options.return_value.chat.completions.create
        self.sleep = self.enterContext(patch.object(llm.time, "sleep"))
        llm.reset_token_stats()
        self.addCleanup(llm.reset_token_stats)

    def test_retry_does_not_modify_regular_client(self):
        self.request.side_effect = [TimeoutError("timeout"), reply('{"ok":true}')]
        with llm.stage_scope("refinement_r2", limit_refinement=True):
            self.assertTrue(llm.chat_json("a")["ok"])
        self.assertEqual(self.client.with_options.call_args_list,
                         [call(timeout=1200, max_retries=0)] * 2)
        self.assertEqual(llm.get_token_stats()[0]["total_tokens"], 6)
        self.sleep.assert_called_once_with(2)
        normal = self.client.chat.completions.create
        normal.return_value = reply("{}")
        for stage in ("generation", "verification_r2", "test_skill", "refinement_r2"):
            with llm.stage_scope(stage):
                llm.chat_json("default")
        self.assertEqual(normal.call_count, 4)

    def test_length_retry_shares_limit_with_timeout(self):
        self.request.side_effect = [reply('{"body":', "length"), TimeoutError("timeout")]
        with llm.stage_scope("refinement_r3", limit_refinement=True), self.assertRaises(TimeoutError):
            llm.chat_json("a")
        self.assertEqual(self.request.call_count, 2)
        self.assertEqual(llm.get_token_stats()[0]["total_tokens"], 6)
        self.assertEqual(llm._stage_var.get(), "unknown")

    def test_nonretryable_exception(self):
        self.request.side_effect = ValueError("invalid request")
        with llm.stage_scope("refinement_r2", limit_refinement=True), self.assertRaises(ValueError):
            llm.chat_json("a")
        self.request.assert_called_once()
        self.sleep.assert_not_called()


class BirdResume(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.addCleanup(llm.reset_token_stats)
        self.root = Path(temp.name)
        self.old, self.new = self.root / "old", self.root / "new"
        self.enterContext(patch.dict(os.environ, OPENAI_COMPATIBLE_MODEL="mock",
                                     LLM_TRACE_DIR=str(self.old / "traces"), clear=True))
        self.enterContext(patch.object(llm.time, "sleep"))
        self.client = self.enterContext(patch.object(llm, "_get_router_client")).return_value
        self.enterContext(patch.object(llm, "_get_embedding_client", side_effect=AssertionError))
        db = self.root / "db"
        db.mkdir()
        (db / "db.sqlite").touch()
        data = {split: [dict(id=f"{split}{i}", db_id="db", prompt="SQL?", SQL="SELECT 1")
                        for i in range(n)] for split, n in (("train", 1), ("val", 3), ("test", 2))}
        self.enterContext(patch.object(searchqa, "load_splits", return_value=data))
        self.argv = ["fixed", "--benchmark", "bird", "--db-root", str(self.root),
                     "--config", str(Path(pipeline.__file__).with_name("config.yaml"))]

        def induce(*args, **kwargs):
            llm.chat("summary", model="mock")
            llm.chat_json("abstract", model="mock")
            analysis = SkillAnalysis("a", "bird", "BIRD", "binary", "abstract", 1, 1, 0)
            pipeline.save_analysis(analysis, kwargs["artifact_dir"])
            return analysis

        def respond(**kwargs):
            stage = llm._stage_var.get()
            if "response_format" not in kwargs:
                return reply("SELECT 1" if stage in ("verification_r2", "test_skill") else "SELECT 0")
            return reply('{"body":"original","micro_recommendation":"check joins"}')

        self.client.chat.completions.create.side_effect = respond
        self.induction = self.enterContext(patch.object(pipeline, "run_induction", side_effect=induce))
        with patch.object(sys, "argv", self.argv + ["--output", str(self.old / "test")]), \
                patch.object(pipeline, "refine_skill", side_effect=TimeoutError("timeout")), \
                self.assertRaises(TimeoutError):
            searchqa.main()
        self.history = llm.get_token_stats()
        self.args = ["--resume-from", str(self.old), "--resume-round", "2"]
        os.environ["LLM_TRACE_DIR"] = str(self.new / "traces")
        self.client.reset_mock()
        self.refine = self.client.with_options.return_value.chat.completions.create

    def resume(self, *extra):
        with patch.object(sys, "argv", self.argv + ["--output", str(self.new / "test"), *self.args, *extra]):
            searchqa.main()

    def test_recovery_and_accounting(self):
        self.resume("--check")
        self.assertFalse(self.new.exists())
        self.assertFalse(self.client.mock_calls)
        self.refine.return_value = reply('{"body":"revised"}')
        with patch.object(pipeline, "generate_skill", side_effect=AssertionError), \
                patch.object(pipeline, "collect_trajectories", side_effect=AssertionError):
            self.resume()
        self.induction.assert_called_once()
        self.refine.assert_called_once()
        self.assertIn("check joins", self.refine.call_args.kwargs["messages"][-1]["content"])
        out = self.new / "test"
        run, = (out / "artifacts/runs").iterdir()
        self.assertFalse((run / "verification/round_1").exists())
        self.assertTrue((run / "verification/round_2/verification_summary.json").exists())
        self.assertEqual(json.loads((run / "resume.json").read_text())["retained_chat_usage"], self.history)
        total = json.loads((run / "token_usage.json").read_text())
        # One refinement, three answers, three case analyses, one synthesis.
        self.assertEqual(sum(x["total_tokens"] for x in total),
                         sum(x["total_tokens"] for x in self.history) + 8 * 6)
        self.assertEqual(sum(x["total_tokens"] for x in json.loads((out / "test_token_usage.json").read_text())), 24)
        self.assertEqual(json.loads((out / "summary.json").read_text())["final"]["ex"], 1.0)

    def test_ignore_later_rounds_and_test_in_old_traces(self):
        for role, stages in (("target", ["verification_r2", "test_baseline", "test_skill"]),
                             ("optimizer", ["refinement_r2", "unknown", "verification_r2"])):
            path = self.old / "traces" / f"{role}.jsonl"
            row = json.loads(path.read_text().splitlines()[0])
            with path.open("a") as f:
                for stage in stages:
                    f.write(json.dumps(dict(row, stage=stage, call_id=role + stage)) + "\n")
        self.refine.side_effect = TimeoutError("timeout")
        with self.assertRaises(TimeoutError):
            self.resume()
        self.assertEqual(llm.get_token_stats(), self.history)

    def test_mismatched_feedback_is_rejected_before_requests(self):
        f, = self.old.glob("test/artifacts/runs/*/verification/round_1/verification_case_analyses.json")
        data = json.loads(f.read_text())
        data["revision_guidance"] = '{"other":"run"}'
        f.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "Optimizer trace"):
            self.resume()
        self.assertFalse(self.client.mock_calls)
        self.assertFalse(self.new.exists())

    def test_second_timeout_propagates_without_fresh_start(self):
        self.refine.side_effect = TimeoutError("timeout")
        with self.assertRaises(TimeoutError):
            self.resume()
        self.assertEqual(self.refine.call_count, 2)
        self.assertEqual(llm.get_token_stats(), self.history)
        self.assertFalse((self.new / "test/summary.json").exists())

    def test_protect_source_and_reject_wrong_settings(self):
        for args in (["--output", str(self.old / "other")], ["--skill-repo", "existing"],
                     ["--train-keep-ratio", "0.5"], ["--resume-round", "3"]):
            with self.assertRaises(SystemExit):
                self.resume(*args)
        with patch.dict(os.environ, LLM_TRACE_DIR=str(self.old / "traces")), self.assertRaises(SystemExit):
            self.resume()
        with patch.dict(os.environ, OPENAI_COMPATIBLE_MODEL="other"), self.assertRaises(ValueError):
            self.resume()
        self.assertFalse(self.new.exists())
        self.assertFalse(self.client.mock_calls)

    def test_corrupt_or_missing_trace_is_rejected(self):
        f = self.old / "traces/optimizer.jsonl"
        records = f.read_text().splitlines()
        for bad in (records[:-1], records[:1] + records,
                    [json.dumps(dict(json.loads(records[0]), usage=None)), *records[1:]]):
            f.write_text("\n".join(bad) + "\n")
            with self.assertRaises(ValueError):
                self.resume()
        self.assertFalse(self.new.exists())
        self.assertFalse(self.client.mock_calls)
