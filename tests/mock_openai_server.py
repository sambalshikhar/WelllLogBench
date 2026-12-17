#!/usr/bin/env python3
"""Deterministic OpenAI-compatible mock server for prompt-parity tests.

Every /v1/chat/completions request is appended (messages + request extras) to a JSONL log, and the reply is a
deterministic function of the request content, so two runs that send the same prompts receive the same replies and
therefore continue identically. No model is involved.

    python tests/mock_openai_server.py --port 8099 --log /tmp/requests.jsonl --model my-model
"""
import argparse
import hashlib
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LOCK = threading.Lock()


def reply_for(body):
    msgs = body.get("messages", [])
    text = "\n".join(str(m.get("content", "")) for m in msgs)
    h = hashlib.sha256(text.encode()).hexdigest()
    low = text.lower()
    if "llm response:" in low and "ground truth:" in low and "free thinking" in low:     # reference-judge call
        keys = ["Accuracy", "Precision", "Faithfulness", "Coverage", "Conciseness", "Hallucination", "Repetition", "Clarity",
                "Completeness", "Conclusion by Reference", "Petrophysical Claims by Reference", "Data Limitations Score by Reference",
                "Log Utilization by Reference", "Petrophysics Claims (Free Thinking)", "Petrophysics Chain of Thought (Free Thinking)",
                "Internal Consistency", "Overall Score"]
        d = {}
        for i, k in enumerate(keys):
            d[k] = (int(h[i], 16) % 6) + 4
            d[k + " Reasoning"] = "mock"
        return json.dumps(d)
    if "unit under review" in low or ("numerical accuracy" in low and "reference context" in low):   # numerical judge
        return json.dumps({"Numerical Accuracy": (int(h[0], 16) % 5) + 5, "Numerical Accuracy Reasoning": "mock"})
    if "guidelines:" in low and "select" in low:                 # rule-selection call (an env-gated engine path)
        return "GUIDELINES: [\"G0\", \"G1\"]"
    if "select" in low and ("keys" in low or "features" in low) and "json" in low:   # feature-selection calls
        return "[]"
    body_txt = (f"## Analysis {h[:12]}\n\n" + ("The interval statistics indicate consistent log responses across the analysed depth range. " * 32)
                + "\n\n### Conclusion\n\nThe evidence supports the stated interpretation.")
    return f"A: {body_txt}\n\nREASONING:\n- Derived from the provided interval statistics ({h[12:20]})."


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, obj, code=200):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.rstrip("/").endswith("/models"):
            return self._send({"object": "list", "data": [{"id": self.server.model, "object": "model"}]})
        self._send({"error": "not found"}, 404)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        content = reply_for(body)
        with LOCK, open(self.server.log, "a") as f:
            f.write(json.dumps({"model": body.get("model"), "messages": body.get("messages"),
                                "extra": {k: v for k, v in body.items() if k not in ("messages", "model")}}) + "\n")
        self._send({"id": "mock", "object": "chat.completion", "created": int(time.time()), "model": body.get("model"),
                    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--log", required=True)
    ap.add_argument("--model", default="mock-model")
    a = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    srv.log, srv.model = a.log, a.model
    srv.serve_forever()


if __name__ == "__main__":
    main()
