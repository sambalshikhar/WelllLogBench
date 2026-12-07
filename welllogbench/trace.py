"""Trace a run's model calls: every request and reply written to an events file, each reply streamed as it arrives.

A prompt driver (welllogbench/engines/*/eval_generate_*.py) and the stage-2 synthesis each create an OpenAI client
and call `chat.completions.create` for every model call. With WELLLOGBENCH_TRACE set to a file, that client is one
that also writes what it sends and what comes back to the file, one JSON object per line:

  {"kind": "call",  "n": 1, "pid": P, "t": seconds, "model": NAME, "messages": [{"role", "content"}], "params": {...}}
  {"kind": "delta", "n": 1, "pid": P, "reasoning": "...", "content": "..."}        the pieces since the last delta
  {"kind": "reply", "n": 1, "pid": P, "content": "...", "reasoning": "...", "finish_reason": "stop",
   "usage": {"prompt_tokens", "completion_tokens"}, "seconds": S}                 or "error": "..." in place of the reply

The drivers run unchanged and build the same prompts: only the transport differs (the reply is read as a stream and
handed to the driver whole, as a non-streamed reply is). A server that refuses a streamed request is asked again
without streaming. A reply whose reasoning the server left in the text is handed over split (reasoning.py).

WELLLOGBENCH_SERVED_AS: the model name the server exposes, sent as each request's `model`. A profile that pins a
served name (welllog-llm-grpo) keeps it for the drivers' own decisions, so a server may expose the model under any
name.

    python -m welllogbench.trace DRIVER.py [driver arguments...]     run a driver script with its calls traced

infer.py runs the drivers this way when WELLLOGBENCH_TRACE is set; stage2.py's client is traced by install().
"""
import json
import os
import runpy
import sys
import threading
import time
from types import SimpleNamespace

from . import reasoning as R

ENV_FILE, ENV_ALIAS = "WELLLOGBENCH_TRACE", "WELLLOGBENCH_SERVED_AS"
DELTA_EVERY = 0.25          # seconds between the delta events of one call
_lock = threading.Lock()
_count = [0]
_installed = [False]


def emit(event: dict) -> None:
    """Append one event to the trace file (a line is written whole: several driver processes share the file)."""
    path = os.environ.get(ENV_FILE)
    if not path:
        return
    line = json.dumps({**event, "pid": os.getpid(), "t": round(time.time(), 3)}, ensure_ascii=False, default=str) + "\n"
    with _lock:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(line)


def _text(content) -> str:
    """A message's text (a multimodal message: its text parts; an image is noted, not copied)."""
    if isinstance(content, str):
        return content
    parts = []
    for part in content or []:
        if isinstance(part, dict) and part.get("type") == "text":
            parts.append(str(part.get("text", "")))
        elif isinstance(part, dict):
            parts.append(f"[{part.get('type', 'part')}]")
    return "\n".join(parts)


def _reply(content, reasoning, finish, usage, model):
    """The reply as the drivers read a non-streamed one: choices[0].message.content, finish_reason, model, usage."""
    message = SimpleNamespace(role="assistant", content=content, reasoning_content=reasoning or None,
                              reasoning=reasoning or None, tool_calls=None)
    return SimpleNamespace(id="traced", model=model, object="chat.completion", usage=usage,
                           choices=[SimpleNamespace(index=0, message=message, finish_reason=finish or "unknown")])


def traced(create):
    """`chat.completions.create` with its calls traced and its reply streamed."""
    def call(*args, **kw):
        if args or kw.get("stream"):                              # not a call the drivers make: left as it is
            return create(*args, **kw)
        with _lock:
            _count[0] += 1
            n = _count[0]
        asked = kw.get("model")
        alias = os.environ.get(ENV_ALIAS)
        if alias:
            kw = {**kw, "model": alias}
        emit({"kind": "call", "n": n, "model": asked, "served_as": kw.get("model"),
              "messages": [{"role": m.get("role"), "content": _text(m.get("content"))} for m in kw.get("messages", [])],
              "params": {k: kw[k] for k in ("temperature", "top_p", "max_tokens", "extra_body", "reasoning_effort") if k in kw}})
        t0 = time.time()
        content, reasoning, finish, usage, got = [], [], None, None, False
        try:
            try:
                stream = create(**kw, stream=True, stream_options={"include_usage": True})
                pend_c, pend_r, last = [], [], time.time()
                for chunk in stream:
                    got = True
                    if getattr(chunk, "usage", None):
                        usage = chunk.usage
                    for choice in getattr(chunk, "choices", None) or []:
                        delta = getattr(choice, "delta", None)
                        piece = getattr(delta, "content", None) or ""
                        think = getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None) or ""
                        if piece:
                            content.append(piece)
                            pend_c.append(piece)
                        if think:
                            reasoning.append(think)
                            pend_r.append(think)
                        finish = getattr(choice, "finish_reason", None) or finish
                    if (pend_c or pend_r) and time.time() - last >= DELTA_EVERY:
                        emit({"kind": "delta", "n": n, "content": "".join(pend_c), "reasoning": "".join(pend_r)})
                        pend_c, pend_r, last = [], [], time.time()
                if pend_c or pend_r:
                    emit({"kind": "delta", "n": n, "content": "".join(pend_c), "reasoning": "".join(pend_r)})
                if not got:                                       # a server that answers a streamed request with no stream
                    raise RuntimeError("no stream")
            except Exception:
                if got:                                           # the stream broke part-way: the driver sees the failure
                    raise
                whole = create(**kw)                              # a server that does not stream: the reply whole
                msg = whole.choices[0].message
                content = [msg.content or ""]
                reasoning = [getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None) or ""]
                finish, usage = getattr(whole.choices[0], "finish_reason", None), getattr(whole, "usage", None)
        except Exception as exc:
            emit({"kind": "reply", "n": n, "error": f"{type(exc).__name__}: {exc}"[:600], "seconds": round(time.time() - t0, 2)})
            raise
        text, think = R.split("".join(content), "".join(reasoning))       # a reply the server left unsplit (reasoning.py)
        tokens = {k: getattr(usage, k, None) for k in ("prompt_tokens", "completion_tokens", "total_tokens")} if usage else {}
        emit({"kind": "reply", "n": n, "content": text, "reasoning": think, "finish_reason": finish, "usage": tokens,
              "seconds": round(time.time() - t0, 2)})
        return _reply(text, think, finish, usage, asked)
    return call


def install() -> bool:
    """Make every OpenAI client created from now on a traced one (when WELLLOGBENCH_TRACE is set). Idempotent."""
    if not os.environ.get(ENV_FILE) or _installed[0]:
        return _installed[0]
    import openai

    class TracedOpenAI(openai.OpenAI):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            completions = self.chat.completions                   # (cached on the client: the wrapped call stays)
            completions.create = traced(completions.create)

    openai.OpenAI = TracedOpenAI
    _installed[0] = True
    return True


def main(argv=None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        raise SystemExit("usage: python -m welllogbench.trace DRIVER.py [driver arguments...]")
    driver = os.path.abspath(argv[0])
    install()
    sys.argv = [driver, *argv[1:]]
    sys.path[0:0] = [os.path.dirname(driver)]                     # as `python DRIVER.py` has it: the driver's own folder first
    runpy.run_path(driver, run_name="__main__")


if __name__ == "__main__":
    main()
