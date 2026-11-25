"""Env-gated retry for EMPTY completions (EOS with no post-think content — the K2-Think DPO pathology).
EMPTY_RESPONSE_RETRIES=N (default 0 = off, byte-identical behavior): re-issue the same chat request up to N
extra times when choices[0].message.content is empty/None; returns the last response otherwise unchanged."""
import os

def _n():
    try: return int(os.environ.get("EMPTY_RESPONSE_RETRIES", "0") or 0)
    except ValueError: return 0

class _Completions:
    def __init__(self, inner): self._inner = inner
    def create(self, *a, **kw):
        n = _n(); r = None
        for attempt in range(n + 1):
            r = self._inner.create(*a, **kw)
            try:
                c = r.choices[0].message.content; fr = getattr(r.choices[0], "finish_reason", "?")
            except Exception:
                return r
            if isinstance(c, str) and c.strip():
                return r
            if attempt < n:
                print(f"  [empty-retry] empty content (finish_reason={fr}); retry {attempt+1}/{n}", flush=True)
        return r
    def __getattr__(self, name): return getattr(self._inner, name)

class _Chat:
    def __init__(self, inner): self._inner = inner; self.completions = _Completions(inner.completions)
    def __getattr__(self, name): return getattr(self._inner, name)

class _Client:
    def __init__(self, inner): self._inner = inner; self.chat = _Chat(inner.chat)
    def __getattr__(self, name): return getattr(self._inner, name)

def wrap(client):
    return _Client(client) if _n() > 0 else client
