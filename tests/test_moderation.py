"""Offline regression tests for per-trajectory content moderation."""
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import call, patch

from openai import BadRequestError

import llm
from agents.induction import load_analysis, run_induction
from models import TaskInstance, TaskType, Trajectory


def refusal(message="系统检测到输入或生成内容可能包含不安全或敏感内容", code=None):
    response = SimpleNamespace(status_code=400, request=SimpleNamespace(headers={}),
                               headers={}, history=[], next_request=None)
    return BadRequestError(message, response=response, body={"code": code})


def reply(text):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
        content=text, tool_calls=None))], usage=SimpleNamespace(prompt_tokens=3, completion_tokens=2))


class ModerationTests(unittest.TestCase):
    def setUp(self):
        client = self.enterContext(patch.object(llm, "_get_router_client")).return_value
        self.create = client.chat.completions.create
        self.sleep = self.enterContext(patch.object(llm.time, "sleep"))
        self.trace = self.enterContext(patch.object(llm, "record_success"))
        self.enterContext(patch.object(llm, "tqdm", None))
        llm.reset_token_stats()
        self.addCleanup(llm.reset_token_stats)

    def test_retry_preserves_request_and_counts_success_once(self):
        for error in (refusal(), refusal("blocked", "content_filter"), TimeoutError("timed out")):
            with self.subTest(error=error):
                self.create.side_effect = [error, reply("summary")]
                self.assertEqual(llm.chat("input"), "summary")
                self.assertEqual(self.create.call_args_list[-2], self.create.call_args_list[-1])
        self.assertEqual(self.create.call_count, 6)
        self.assertEqual(self.sleep.call_args_list, [call(2)] * 3)
        self.assertEqual(self.trace.call_count, 3)
        self.assertEqual(llm.get_token_stats()[0]["total_tokens"], 15)

    def test_unrelated_errors_propagate(self):
        forbidden = refusal()
        forbidden.status_code = 403
        for error in (refusal("invalid max_tokens"), forbidden, ValueError("bad input")):
            self.create.reset_mock()
            self.create.side_effect = error
            with self.assertRaises(type(error)) as raised:
                self.induce(["x"], [])
            self.assertIs(raised.exception, error)
            self.assertEqual(self.create.call_count, 1)
        self.trace.assert_not_called()

    def test_non_summary_refusal_still_raises(self):
        self.create.side_effect = refusal()
        with self.assertRaises(BadRequestError):
            llm.chat("generate")
        self.assertEqual(self.create.call_count, 6)
        self.trace.assert_not_called()

    def induce(self, failures, successes, folder=None):
        def traj(key):
            return Trajectory("t-" + key, key, {}, [], "", success=key in successes)

        self.failures = [traj(k) for k in failures]
        instances = [TaskInstance(k, k) for k in failures + successes]
        with patch.object(llm, "chat_json", return_value={}), \
                patch.object(llm, "embed", side_effect=lambda texts, **kw: [[1.0]] * len(texts)):
            return run_induction(self.failures, [traj(k) for k in successes], instances,
                                 TaskType.BINARY, max_workers=3, artifact_dir=folder)

    def test_rejected_summaries_stay_aligned_through_clustering_and_pairing(self):
        def complete(**kw):
            key = kw["messages"][0]["content"].split("## Task Input\n")[1].splitlines()[0]
            if key in ("b", "d"):
                raise refusal()
            return reply("summary-" + key)

        self.create.side_effect = complete
        with tempfile.TemporaryDirectory() as folder, self.assertLogs("agents.induction") as logs:
            result = self.induce(["a", "b", "c"], ["d", "e"], folder)
            self.assertEqual(load_analysis(folder).metadata, result.metadata)
        self.assertEqual(len(logs.records), 2)
        self.assertEqual(self.create.call_count, 2 * 6 + 3)
        self.assertEqual(self.sleep.call_count, 2 * 5)
        self.assertEqual(self.trace.call_count, 3)
        self.assertEqual([t.instance_id for t in self.failures], ["a", "b", "c"])
        self.assertEqual((result.n_total, result.n_failures, result.n_successes), (3, 2, 1))
        self.assertEqual(result.metadata["moderation_skip_count"], 2)
        self.assertEqual([r["trajectory_id"] for r in result.metadata["moderation_skips"]], ["t-b", "t-d"])
        cluster, = result.failure_clusters
        self.assertEqual(cluster.member_instance_ids, ["a", "c"])
        self.assertEqual(cluster.member_summaries, ["summary-a", "summary-c"])
        self.assertEqual([(p.failure_instance_id, p.success_instance_id)
                          for p in result.contrastive_pairs], [("a", "e"), ("c", "e")])

    def test_no_refusals_keeps_analysis_unchanged(self):
        self.create.return_value = reply("ok")
        result = self.induce(["a"], ["b"])
        self.assertEqual(self.create.call_count, 2)
        self.sleep.assert_not_called()
        self.assertNotIn("moderation_skips", result.metadata)
        self.assertEqual((result.n_total, result.n_failures, result.n_successes), (2, 1, 1))

    def test_all_success_summaries_rejected_keeps_failure_cluster(self):
        self.create.side_effect = [reply("kept")] + [refusal()] * 6
        with self.assertLogs("agents.induction"):
            result = self.induce(["a"], ["b"])
        self.assertEqual(result.failure_clusters[0].member_summaries, ["kept"])
        self.assertEqual(result.success_clusters, [])
        self.assertEqual(result.contrastive_pairs, [])

    def test_all_failure_summaries_rejected_stops_before_successes(self):
        self.create.side_effect = refusal()
        with self.assertLogs("agents.induction"), self.assertRaisesRegex(RuntimeError, "all failure"):
            self.induce(["a"], ["b"])
        self.assertEqual(self.create.call_count, 6)
        self.assertEqual(self.sleep.call_args_list, [call(n) for n in (2, 4, 8, 16, 32)])
        self.trace.assert_not_called()
