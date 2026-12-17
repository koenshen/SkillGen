"""Offline checks for the OpenAI-compatible chat wrappers."""
import json
import os
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

from openai.types.chat import ChatCompletion

import llm
import trace_recorder


def reply(content, finish="stop", **fields):
    return ChatCompletion(
        id="resp-1", object="chat.completion", created=0, model="served",
        headers={"Authorization": "private"},
        choices=[dict(index=0, finish_reason=finish, message=dict(
            role="assistant", content=content, reasoning_content="观察", **fields))],
        usage=dict(prompt_tokens=4, completion_tokens=2, total_tokens=6,
                   completion_tokens_details={"reasoning_tokens": 1}),
    )


class ChatTraces(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "traces"
        env = patch.dict(os.environ, LLM_TRACE_DIR=str(self.root),
                         OPTIMIZER_OPENAI_COMPATIBLE_MAX_TOKENS="20",
                         TARGET_OPENAI_COMPATIBLE_MAX_TOKENS="15")
        env.start()
        self.addCleanup(env.stop)
        llm.reset_token_stats()
        self.addCleanup(llm.reset_token_stats)

    def records(self, role):
        return [json.loads(line) for line in (self.root / f"{role}.jsonl").read_text().splitlines()]

    def test_roles_actual_requests_and_retries(self):
        tool = dict(id="t", type="function", function=dict(name="run", arguments="{}"))
        target = reply(None, "tool_calls", tool_calls=[tool])
        replies = [reply("text"), reply('{"ok":', "length"), reply('{"ok":1}'), target]
        messages = [{"role": "user", "content": "问题"}]
        state = random.getstate()
        with patch.object(llm, "_router_chat_create", side_effect=replies) as create, llm.stage_scope("dev"):
            self.assertEqual(llm.chat("prompt", system="system", model="same"), "text")
            self.assertEqual(llm.chat_json("json", model="same", max_tokens=8), {"ok": 1})
            msg = llm.chat_multi_turn(messages, model="same", tools=[{"type": "function"}])
        self.assertIs(msg, target.choices[0].message)
        self.assertEqual(state, random.getstate())
        messages.clear()
        rows = self.records("optimizer") + self.records("target")
        self.assertEqual([r["role"] for r in rows], ["optimizer"] * 3 + ["target"])
        self.assertEqual([r["request"]["max_tokens"] for r in rows], [20, 8, 16, 15])
        self.assertEqual([r["request"] for r in rows[:3]], [c.kwargs for c in create.call_args_list[:3]])
        self.assertEqual(rows[-1]["request"]["messages"][0]["content"], "问题")
        self.assertEqual(rows[-1]["response"]["tool_calls"], [tool])
        self.assertEqual(rows[1]["response"]["finish_reason"], "length")
        self.assertEqual(rows[1]["response"]["content"], '{"ok":')
        self.assertNotIn("private", str(rows))
        for row in rows:
            self.assertEqual((row["method"], row["stage"], row["response_id"]), ("SkillGen", "dev", "resp-1"))
            self.assertEqual((row["model"], row["response"]["reasoning_content"]), ("served", "观察"))
            self.assertEqual(row["usage"]["completion_tokens_details"]["reasoning_tokens"], 1)
        self.assertEqual(sum(r["total_tokens"] for r in llm.get_token_stats()), 24)

    def test_unreported_usage_stays_null_and_request_headers_are_excluded(self):
        response = reply("answer")
        response.usage = None
        response.choices[0].message.reasoning_content = None
        request = {"model": "served", "messages": [], "api_key": "private", "extra_headers": {"X": "private"}}
        trace_recorder.record_success("target", "test_skill", request, response)
        row, = self.records("target")
        self.assertEqual(row["request"], {"model": "served", "messages": []})
        self.assertIsNone(row["response"]["reasoning_content"])
        self.assertIsNone(row["usage"])

    def test_threaded_stage_and_unique_ids(self):
        with patch.object(llm, "_router_chat_create", return_value=reply("ok")), llm.stage_scope("train"):
            llm.run_concurrent(llm.chat, [(str(i),) for i in range(50)])
        rows = self.records("optimizer")
        self.assertEqual(len(rows), 50)
        self.assertEqual(len({r["call_id"] for r in rows}), 50)
        self.assertEqual({r["stage"] for r in rows}, {"train"})

    def test_disabled_and_failed_writes_preserve_calls(self):
        with patch.object(llm, "_router_chat_create", return_value=reply("ok")) as create:
            with patch.dict(os.environ, LLM_TRACE_DIR=""):
                self.assertEqual(llm.chat("q"), "ok")
                self.assertFalse(self.root.exists())
            self.root.touch()
            with patch.object(trace_recorder.logger, "warning", side_effect=OSError):
                self.assertEqual(llm.chat("q"), "ok")
            self.assertEqual(create.call_count, 2)
            self.assertEqual(llm.get_token_stats()[0]["calls"], 2)
