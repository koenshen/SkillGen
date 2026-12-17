"""Optional, append-only provider traces, independent of SkillGen's token counters."""
from __future__ import annotations

import json
import logging
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

logger = logging.getLogger(__name__)
_trace_lock = threading.Lock()
_TRACE_FIELDS = ("model", "messages", "temperature", "max_tokens", "tools", "response_format")


def _trace_json(value):
    if isinstance(value, SimpleNamespace):
        return vars(value)
    return value.model_dump(exclude_unset=True)


def record_success(role: str, stage: str, request: dict, resp) -> None:
    """Record each SDK reply before retries, tool handling or JSON repair."""
    directory = os.environ.get("LLM_TRACE_DIR")
    if not directory:
        return
    try:
        choices = getattr(resp, "choices", None)
        choice = choices[0] if choices else None
        msg = getattr(choice, "message", None)
        reasoning = getattr(msg, "reasoning_content", None)
        answer = {
            "content": getattr(msg, "content", None),
            "reasoning_content": reasoning if reasoning is not None else getattr(msg, "reasoning", None),
            "finish_reason": getattr(choice, "finish_reason", None),
        }
        for field in ("reasoning_details", "thinking", "tool_calls", "refusal"):
            value = getattr(msg, field, None)
            if value is not None:
                answer[field] = value
        record = {
            "call_id": uuid4().hex,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "method": "SkillGen",
            "model": getattr(resp, "model", None) or request["model"],
            "response_id": getattr(resp, "id", None),
            "role": role,
            "stage": stage,
            "request": {key: request[key] for key in _TRACE_FIELDS if key in request},
            "response": answer,
            "usage": getattr(resp, "usage", None),
        }
        line = json.dumps(record, ensure_ascii=False, default=_trace_json, separators=(",", ":")) + "\n"
        path = Path(directory) / f"{role}.jsonl"
        flags = os.O_APPEND | os.O_CREAT | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
        with _trace_lock:
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with os.fdopen(os.open(path, flags, 0o600), "a", encoding="utf-8") as stream:
                stream.write(line)
    except Exception as exc:
        # Neither a trace failure nor its warning should cause another model call.
        try:
            logger.warning("LLM trace write failed (%s): %s", role, type(exc).__name__)
        except Exception:
            pass
