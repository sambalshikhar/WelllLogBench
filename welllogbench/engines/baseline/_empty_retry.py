"""Env-gated retries for BAD completions (the K2-Think early-EOS pathology):
  EMPTY_RESPONSE_RETRIES=N  re-issue when content is empty/None.
  TRUNCATED_RETRIES=N       re-issue when content ends mid-sentence (same terminal test as the kdpz curator:
                            must end with . ! ? ) ] | : * _ after stripping the requirement-echo tail).
Both default 0 (byte-identical behavior). Returns the last response otherwise unchanged."""
import os, re
_ECHO = re.compile(r"\n\s*(DIFFICULTY:|ADDITIONAL_EXTRA_EXTERNAL_INFORMATION|MINIMUM_DATA_REQUIREMENTS|IDEAL_DATA_REQUIREMENTS|DATA REQUIREMENTS|OUTPUT FORMAT)")
def _n(k):
    try: return int(os.environ.get(k, "0") or 0)
    except ValueError: return 0
def _truncated(c):
    post = c
    if "</think>" in post: post = post.rsplit("</think>", 1)[1]
    post = post.strip(); m = _ECHO.search(post)
    if m: post = post[:m.start()].strip()
    return not re.search(r"[.!?)\]|:*_]\s*$", post)
class _Completions:
    def __init__(self, inner): self._inner = inner
    def create(self, *a, **kw):
        ne, nt = _n("EMPTY_RESPONSE_RETRIES"), _n("TRUNCATED_RETRIES"); r = None; e_used = t_used = 0
        sched = [float(x) for x in os.environ.get("RETRY_TEMPS", "0.6,0.8,1.0").split(",") if x.strip()]
        while True:
            k = e_used + t_used
            if k > 0 and sched:   # escalate sampling on retries so a stuck early-EOS draw is not repeated
                kw = dict(kw); kw["temperature"] = sched[min(k - 1, len(sched) - 1)]; kw["top_p"] = float(os.environ.get("RETRY_TOP_P", "0.95"))
            r = self._inner.create(*a, **kw)
            try: c = r.choices[0].message.content; fr = getattr(r.choices[0], "finish_reason", "?")
            except Exception: return r
            if not (isinstance(c, str) and c.strip()):
                if e_used < ne: e_used += 1; print(f"  [empty-retry] empty content (finish_reason={fr}); retry {e_used}/{ne} (temp {sched[min(e_used+t_used-1,len(sched)-1)] if sched else 'default'})", flush=True); continue
                return r
            if nt and fr in ("stop", None, "?") and _truncated(c):
                if t_used < nt: t_used += 1; print(f"  [trunc-retry] content ends mid-sentence ({len(c)} chars); retry {t_used}/{nt} (temp {sched[min(e_used+t_used-1,len(sched)-1)] if sched else 'default'})", flush=True); continue
                return r
            return r
    def __getattr__(self, name): return getattr(self._inner, name)
class _Chat:
    def __init__(self, inner): self._inner = inner; self.completions = _Completions(inner.completions)
    def __getattr__(self, name): return getattr(self._inner, name)
class _Client:
    def __init__(self, inner): self._inner = inner; self.chat = _Chat(inner.chat)
    def __getattr__(self, name): return getattr(self._inner, name)
def wrap(client):
    return _Client(client) if (_n("EMPTY_RESPONSE_RETRIES") > 0 or _n("TRUNCATED_RETRIES") > 0) else client
