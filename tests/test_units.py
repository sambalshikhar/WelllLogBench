#!/usr/bin/env python3
"""Unit tests (no servers): answer cleaning, vLLM configs, serve-command templates, vLLM guard, profiles and the
notes-union switch, CLI.   python tests/test_units.py"""
import json
import os
import tempfile
import shlex
import subprocess
import sys
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from welllogbench import answers, infer, judges, profiles, serve  # noqa: E402
from welllogbench.fleet import render_serve_cmd  # noqa: E402

BODY = "## Porosity assessment\n\n" + "The interval statistics show effective porosity between 0.18 and 0.24 in the clean sands. " * 6


def test_think_end_tags():
    assert "</ifm|think>" in answers.THINK_ENDS
    reasoning = "The user wants a porosity assessment. Let me look at PHIE across the groups first. " * 4
    raw = reasoning + "</ifm|think>\n\n" + BODY
    out = answers.clean(raw)
    assert out is not None and out.startswith("## Porosity assessment") and "The user wants" not in out, out[:120]
    # the engines' parser alone keeps the K2-Horizon reasoning (the bug this guards against)
    assert "The user wants" in (answers.SAN.parse_answer(raw) or "")
    # unchanged behaviour for the other tags and for plain answers
    assert answers.clean(reasoning + "</think>\n\n" + BODY) == answers.clean(BODY) == answers.clean("A: " + BODY)
    # reasoning that never closes is flagged, not judged
    assert answers.clean(reasoning * 3) is None
    assert answers.clean("<ifm|think>" + reasoning) is None


REASONS = "- The comparison rests on the interval statistics of each well, weighted by thickness. " * 4


def test_layout_text_is_removed():
    """The layout the prompts ask for ("A: ... REASONING: ... DIFFICULTY: hard") is not part of the answer, in any of the
    forms models write it."""
    want = answers.clean(BODY)
    for raw in (f"A: {BODY}\n\nREASONING:\n{REASONS}\n\nDIFFICULTY: hard",
                f"A:\n\n{BODY}\n\nDIFFICULTY: hard",
                f"{BODY}\n\n---\n\n## REASONING\n\n{REASONS}",
                f"{BODY}\n\n**Reasoning:**\n\n{REASONS}",
                f"{BODY}\n\n## Reasoning\n\n{REASONS}\n\n## Minimum Data Requirements for This Question Category\n\n- GR, RHOB"):
        out = answers.clean(raw)
        assert out == want, (raw[-160:], out[-160:])
        assert answers.clean(out) == out                         # cleaning twice changes nothing
    # a 'Reasoning' heading that the answer goes on after, or that opens it, is content
    for raw in (f"{BODY}\n\n## Reasoning\n\n{REASONS}\n\n## Conclusions\n\n{BODY}", f"## Reasoning\n\n{BODY}"):
        assert answers.clean(raw) == raw.strip(), raw[:80]


class _FakeJudge:
    """An OpenAI client whose replies come from `reply(user message, number of calls so far)`."""
    def __init__(self, reply):
        self.calls, self.reply, self.chat = [], reply, self
        self.completions = self

    def create(self, messages, **kw):
        from types import SimpleNamespace as N
        self.calls.append(messages[1]["content"])
        return N(choices=[N(message=N(content=self.reply(messages[1]["content"], len(self.calls))), finish_reason="stop")])


def _judge_rows(rows, reply, **kw):
    from types import SimpleNamespace as N
    bench = {judges.B.norm(r["question"]): N(scorable=True, ground_truth="The reference.", split="public60") for r in rows}
    cli, saved = _FakeJudge(reply), (judges._openai, judges.B.load)
    judges._openai, judges.B.load = (lambda *a, **k: cli), (lambda: bench)
    try:
        with tempfile.TemporaryDirectory() as d:
            judges.primary_sync(rows, d, base_url="http://judge/v1", concurrency=1, **kw)
            return cli.calls, [json.loads(l) for l in open(os.path.join(d, "judge_primary.jsonl"))]
    finally:
        judges._openai, judges.B.load = saved


COMPLETE = json.dumps({**{k: 7 for k in judges.J.PRIMARY_SCORE_KEYS}, **{k: "ok" for k in judges.J.PRIMARY_REASONING_KEYS}})


def test_judge_never_reads_layout_text():
    """Rows that did not go through answers.collect (a submission, a sheet) are cleaned at the judge's door."""
    rows = [{"question": "Q1", "status": "ok", "answer": f"A: {BODY}\n\nREASONING:\n{REASONS}\n\nDIFFICULTY: hard"},
            {"question": "Q2", "status": "ok", "answer": BODY}, {"question": "Q3", "status": "ok", "answer": "A: too short"}]
    calls, out = _judge_rows(rows, lambda text, n: COMPLETE)
    assert len(calls) == 2 and len(out) == 2, (len(calls), out)
    assert not any(w in c for c in calls for w in ("A: ##", "REASONING:", "DIFFICULTY")), calls[0][-400:]
    assert rows[0]["answer"].startswith("A: ")                   # the caller's rows are not changed


def test_judge_asks_again_in_passes():
    rows = [{"question": "Q1", "status": "ok", "answer": BODY}, {"question": "Q2", "status": "ok", "answer": BODY}]
    # Q2 is complete at its 8th ask: beyond one round of five, within the second pass
    seen = {"Q2": 0}

    def late(text, n):
        if "Q2" not in text:
            return COMPLETE
        seen["Q2"] += 1
        return COMPLETE if seen["Q2"] == 8 else '{"Accuracy": "Reasoning"}'
    calls, out = _judge_rows(rows, late)
    assert [bool(r["scores"]) for r in out] == [True, True] and len(calls) == 9, (len(calls), out)
    # never complete: four passes of five asks, then the reason is recorded
    calls, out = _judge_rows(rows[:1], lambda text, n: "no scores here")
    assert len(calls) == 20 and out[0]["scores"] is None and "not a complete judgment" in out[0]["error"], (len(calls), out)

    # the server is gone: one pass, and the error says so
    def gone(text, n):
        raise ConnectionError("connection refused")
    sleep, judges.time.sleep = judges.time.sleep, lambda s: None
    try:
        calls, out = _judge_rows(rows[:1], gone)
    finally:
        judges.time.sleep = sleep
    assert len(calls) == 5 and out[0]["error"] == "ConnectionError: connection refused", (len(calls), out)


K2H_TP_PLAN = ('{"base_model_tp_plan": {"layers.*.self_attn.q_proj": "colwise", "layers.*.self_attn.k_proj": "colwise", '
               '"layers.*.self_attn.v_proj": "colwise", "layers.*.self_attn.o_proj": "rowwise", "layers.*.mlp.gate_proj": "colwise", '
               '"layers.*.mlp.up_proj": "colwise", "layers.*.mlp.down_proj": "rowwise"}}')


def k2h_expected(model, plugin, port="8000"):
    """The serve command of the published K2-Horizon GRPO runs (TP2)."""
    return ["vllm", "serve", model, "--served-model-name", "k2think-horizon7b-grpo", "--trust-remote-code", "--model-impl",
            "transformers", "--dtype", "bfloat16", "--tensor-parallel-size", "2", "--port", port, "--max-model-len", "262144",
            "--reasoning-parser-plugin", plugin, "--reasoning-parser", "ifm_think", "--enable-prefix-caching",
            "--gpu-memory-utilization", "0.9", "--max-num-batched-tokens", "8192", "--attention-backend", "TRITON_ATTN",
            "--compilation-config", '{"cudagraph_mode": "PIECEWISE"}',
            "--override-generation-config", '{"temperature": 1.0, "top_p": 0.95, "max_new_tokens": 98304}',
            "--hf-overrides", K2H_TP_PLAN]


def test_vllm_configs():
    plugin = os.path.join(ROOT, "configs", "vllm", "ifm_think_reasoning_parser.py")
    for name, model in (("k2-horizon-3.7b-grpo", "EnergyAI-MBZUAI/WellLogLLM-3.7B"),):
        cfg = serve.load_config(name)
        assert serve.build_argv(cfg) == k2h_expected(model, plugin), name
        assert serve.build_argv(cfg, port=8123, model="/ckpt") == k2h_expected("/ckpt", plugin, "8123")
        assert cfg["env"] == {"VLLM_ROCM_USE_AITER": "0"} and os.path.exists(cfg["reasoning_parser_plugin"])
    judge = serve.load_config(os.path.join(ROOT, "configs", "vllm", "qwen3-next-numerical-judge.yaml"))
    assert serve.build_argv(judge) == ["vllm", "serve", "Qwen/Qwen3-Next-80B-A3B-Instruct", "--served-model-name", "qwen3next-judge",
                                       "--trust-remote-code", "--tensor-parallel-size", "4", "--port", "8001", "--max-model-len",
                                       "131072", "--gpu-memory-utilization", "0.85", "--enable-expert-parallel", "--enforce-eager"]
    ex = serve.build_argv(serve.load_config("custom-model.example"))
    assert ex[:5] == ["vllm", "serve", "your-org/your-model", "--served-model-name", "my-model"]


def test_serve_dry_run():
    out = subprocess.run([sys.executable, "-m", "welllogbench", "serve", "--vllm-config", "k2-horizon-3.7b-grpo", "--port", "8005",
                          "--gpus", "0,1", "--dry-run", "--", "--seed", "1"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    toks = shlex.split(out)
    env = dict(t.split("=", 1) for t in toks[:2])
    assert env == {"VLLM_ROCM_USE_AITER": "0", "CUDA_VISIBLE_DEVICES": "0,1"}, env
    plugin = os.path.join(ROOT, "configs", "vllm", "ifm_think_reasoning_parser.py")
    assert toks[2:] == k2h_expected("EnergyAI-MBZUAI/WellLogLLM-3.7B", plugin, "8005") + ["--seed", "1"], toks


def test_serve_cmd_template_braces():
    t = "vllm serve m --port {port} -tp {tp} --gpus {gpus} --hf-overrides '{\"a\": {\"b\": 1}}' --x {replica} {other}"
    assert render_serve_cmd(t, port=8100, tp=2, gpus="0,1", replica=3) == \
        "vllm serve m --port 8100 -tp 2 --gpus 0,1 --hf-overrides '{\"a\": {\"b\": 1}}' --x 3 {other}"
    try:
        t.format(port=1, tp=1, gpus="", replica=0)
        raise AssertionError("str.format should fail on JSON braces (the bug the renderer fixes)")
    except (KeyError, ValueError, IndexError):
        pass


def test_vllm_guard():
    cfg = serve.load_config("k2-horizon-3.7b-grpo")
    for bad in ("0.21.0", "0.21.3rc1"):
        try:
            serve.check_vllm(cfg, bad, env={})
            raise AssertionError(f"vLLM {bad} must be refused")
        except SystemExit as e:
            assert "grouped RMSNorm" in str(e) and "ALLOW_VLLM_021" in str(e)
    serve.check_vllm(cfg, "0.21.0", env={"ALLOW_VLLM_021": "1"})
    serve.check_vllm(cfg, "0.1.dev19253+g5f76ae224", env={})
    serve.check_vllm(cfg, None, env={})                          # unknown version: note only
    serve.check_vllm(serve.load_config("qwen3-next-numerical-judge"), "0.21.0", env={})   # no guard for the judge


def test_nvidia_configs():
    """configs/vllm/nvidia: vLLM >= 0.30 native K2-Horizon, one GPU per copy, data parallel behind one port."""
    for name, model in (("nvidia/k2-horizon-3.7b-grpo", "EnergyAI-MBZUAI/WellLogLLM-3.7B"),):
        cfg = serve.load_config(name)
        argv = serve.build_argv(cfg)
        assert argv[:5] == ["vllm", "serve", model, "--served-model-name", "k2think-horizon7b-grpo"], argv
        for flag in (["--reasoning-parser", "k2_horizon"], ["--chat-template-content-format", "string"],
                     ["--tensor-parallel-size", "1"], ["--max-model-len", "262144"]):
            i = argv.index(flag[0])
            assert argv[i:i + 2] == flag, (name, flag)
        assert "--model-impl" not in argv and "--data-parallel-size" not in argv       # native class; one copy by default
        dp = serve.build_argv(dict(cfg, data_parallel_size=8), port=8100)
        i = dp.index("--data-parallel-size")
        assert dp[i:i + 4] == ["--data-parallel-size", "8", "--data-parallel-rpc-port", str(29500 + 8100 % 500)], dp
        assert serve.build_argv(dict(cfg, data_parallel_size=8), port=8101)[i + 3] != dp[i + 3]   # one RPC port per server
        for old in ("0.21.0", "0.29.9", "0.26.0"):
            try:
                serve.check_vllm(cfg, old, env={})
                raise AssertionError(f"vLLM {old} must be refused by {name}")
            except SystemExit as e:
                assert "too old" in str(e) and "0.30.0" in str(e)
        serve.check_vllm(cfg, "0.29.0", env={"ALLOW_OLD_VLLM": "1"})
        for ok in ("0.30.0", "0.31.2", None):
            serve.check_vllm(cfg, ok, env={})
    judge = serve.load_config("nvidia/qwen3-next-numerical-judge")
    assert "--enforce-eager" not in serve.build_argv(judge) and judge["tensor_parallel_size"] == 4
    # the reference judge: the serve command of the leaderboard's judging
    ref = serve.load_config("nvidia/qwen4-reference-judge")
    assert serve.build_argv(ref) == ["vllm", "serve", "Qwen/Qwen4-35B-A3B", "--served-model-name", "Qwen/Qwen4-35B-A3B",
                                     "--trust-remote-code", "--dtype", "bfloat16", "--tensor-parallel-size", "2", "--port", "8002",
                                     "--data-parallel-size", "4", "--data-parallel-rpc-port", str(29500 + 8002 % 500),
                                     "--max-model-len", "262144", "--reasoning-parser", "qwen4", "--enable-prefix-caching",
                                     "--gpu-memory-utilization", "0.9", "--limit-mm-per-prompt", '{"image": 0, "video": 0}']
    assert serve.server_env(ref)["VLLM_ENGINE_READY_TIMEOUT_S"] == "3600"
    serve.check_vllm(ref, "0.30.0", env={})                     # another build: a note only
    out = subprocess.run([sys.executable, "-m", "welllogbench", "worker", "--help"], cwd=ROOT, capture_output=True, text=True).stdout
    assert "--endpoint" in out


def test_reference_judge():
    """The default reference judge is Qwen4-35B-A3B with the leaderboard's request settings, on your own server."""
    from welllogbench import cli, judges
    from welllogbench import benchmark as B
    assert cli.REFERENCE_JUDGE == judges.REFERENCE_JUDGE == "Qwen/Qwen4-35B-A3B"
    s = judges.REFERENCE_JUDGES[judges.REFERENCE_JUDGE]
    assert (s["temperature"], s["top_p"], s["presence_penalty"], s["max_tokens"]) == (1.0, 0.95, 0.0, 114688)
    assert s["extra_body"] == {"top_k": 20, "min_p": 0.0, "chat_template_kwargs": {"reasoning_effort": "high"}}
    out = subprocess.run([sys.executable, "-m", "welllogbench", "run", "--help"], cwd=ROOT, capture_output=True, text=True).stdout
    assert "Qwen/Qwen4-35B-A3B" in " ".join(out.split())
    qa = next(q for q in B.load().values() if q.scorable)
    rows = [{"question": qa.question, "answer": "x" * 300, "status": "ok", "type": qa.type}]
    for call in (lambda d: judges.primary_sync(rows, d), lambda d: judges.primary_batch_submit(rows, d)):
        try:
            call(tempfile.mkdtemp())
            raise AssertionError("the Qwen4 judge needs --judge-base-url and sync mode")
        except SystemExit as e:
            assert "qwen4-reference-judge" in str(e), e


def test_depth_unit_per_basin():
    """COSTA and Danish prompts state ft (the depth-log line too); GeoLink prompts as run (m)."""
    from welllogbench.infer import _driver_env
    from welllogbench.profiles import load_profile
    prof = load_profile("welllog-llm-grpo", tempfile.mkdtemp())
    for basin, unit in (("costa", "ft"), ("danish", "ft"), ("geolink", None)):
        env = _driver_env(prof, prof["single"], basin, "porosity", "http://x/v1", {}, tempfile.mkdtemp())
        assert env.get("DEPTH_UNIT") == unit and bool(env.get("BASIN_UNITS_FIX")) == bool(unit), (basin, env.get("DEPTH_UNIT"))
    import importlib, sys as _sys
    _sys.path.insert(0, os.path.join(ROOT, "welllogbench", "engines", "posttrained_grpo"))
    td3 = importlib.import_module("_td3_assets")
    block = "LOG MEASUREMENT UNITS REFERENCE:\n- DEPT: m (Measured depth)\n- DT: us/m (Sonic)\n- GR: gAPI (Gamma ray)"
    os.environ["DEPTH_UNIT"] = "ft"
    try:
        assert td3._depth_units(block) == block.replace("DEPT: m (", "DEPT: ft (").replace("us/m (", "us/ft (")
    finally:
        os.environ.pop("DEPTH_UNIT")
    assert td3._depth_units(block) == block


def test_profiles_and_notes_union():
    assert profiles.available() == ["dfs", "full-context", "welllog-llm-grpo"]
    prof = profiles.load_profile("welllog-llm-grpo", "/tmp/x")
    for stage in ("single", "mc_stage1"):
        cfg = profiles.stage_cfg(prof, stage)
        assert cfg["served_model_name"] == "k2think-horizon7b-grpo"
        on = infer._driver_env(prof, cfg, "costa", "porosity", "http://x/v1", {}, "/tmp/wlb_unit_run")
        off = infer._driver_env(prof, cfg, "costa", "porosity", "http://x/v1", {"no_notes_union": True}, "/tmp/wlb_unit_run")
        assert on.get("NOTES_UNION") == "1" and "NOTES_UNION" not in off, stage
        assert {k: v for k, v in on.items() if k != "NOTES_UNION"} == {k: v for k, v in off.items() if k != "NOTES_UNION"}
    assert prof["mc_stage2"]["kind"] == "grpo"
    for name in ("full-context", "dfs"):
        p = profiles.load_profile(name, "/tmp/x")
        assert p["mc_stage2"] == "inline" and "NOTES_UNION" not in str(p)
        try:
            profiles.stage_cfg(p, "single", "k2-qwen35cot-mine")
            raise AssertionError("NAME_GATES must refuse model-switch names")
        except ValueError:
            pass
        try:
            profiles.stage_cfg(p, "single")
            raise AssertionError("--served-model-name is required for open profiles")
        except ValueError:
            pass


def test_select_reasoning_effort():
    """The feature-selection calls take their own thinking level when one is set; every other call keeps the run's."""
    sys.path.insert(0, os.path.join(ROOT, "welllogbench", "engines", "posttrained_grpo"))
    import _reasoning_effort as R
    select = [{"role": "system", "content": "Your task is to select the most relevant key paths from the statistics section of a dataset."},
              {"role": "user", "content": "Question and keys"}]
    answer = [{"role": "system", "content": "You are a petrophysicist."}, {"role": "user", "content": "Question and context"}]
    saved = {k: os.environ.pop(k, None) for k in ("SELECT_REASONING_EFFORT", "REASONING_EFFORT_OVERRIDE")}
    try:
        assert R.is_selection(select) and not R.is_selection(answer) and not R.is_selection(None)
        assert (R.effort(select), R.effort(answer), R.effort()) == ("high", "high", "high")       # unset: as the published runs
        os.environ["SELECT_REASONING_EFFORT"] = "low"
        assert (R.effort(select), R.effort(answer), R.effort()) == ("low", "high", "high")
        os.environ["REASONING_EFFORT_OVERRIDE"] = "medium"
        assert (R.effort(select), R.effort(answer)) == ("low", "medium")
        del os.environ["SELECT_REASONING_EFFORT"]
        assert (R.effort(select), R.effort(answer)) == ("medium", "medium")
    finally:
        for k, v in saved.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v


def test_reasoning_split():
    """A reply the server did not split comes apart at the end of the reasoning; a split or plain reply is unchanged."""
    from welllogbench import reasoning as R
    from welllogbench.ui.server import _keys
    keys = '["statistics.PHIE_overall", "statistics.SW_overall"]'
    assert R.split(keys) == (keys, "")                                             # a plain reply
    assert R.split(BODY, "I looked at PHIE first.") == (BODY, "I looked at PHIE first.")       # the server split it
    # the reasoning left in the text (K2-Horizon at the medium level): out of the reply, with the reasoning
    assert R.split("We need the porosity keys.</ifm|think>\n" + keys) == (keys, "We need the porosity keys.")
    assert R.split("B.</think>\n\n" + BODY, "A. ") == (BODY, "A. B.")
    # the reply behind the tag in the reasoning field (seen at the low level): taken from there
    assert R.split("", "None of the keys fits.</ifm|think>[]") == ("[]", "None of the keys fits.")
    assert R.split("", "reasoning that never closed") == ("", "reasoning that never closed")
    assert answers.THINK_ENDS == answers.SAN.THINK_ENDS + (R.K2_END,) and set(answers.THINK_ENDS) == set(R.ENDS)
    # the page reads a selection's keys from the reply, never from an array the reasoning mentions
    assert _keys('Maybe ["statistics.GR_overall"]?</ifm|think>' + keys) == ["statistics.PHIE_overall", "statistics.SW_overall"]
    # the traced transport hands a driver the two apart, the tag arriving in pieces
    from types import SimpleNamespace as NS
    from welllogbench import trace as T

    def create(**kw):
        chunk = lambda text, finish=None: NS(usage=None, choices=[NS(delta=NS(content=text, reasoning_content=None), finish_reason=finish)])  # noqa: E731
        return iter([chunk(p) for p in ("We need the porosity keys.", "</ifm|th", "ink>\n", keys)] + [chunk(None, "stop")])
    message = T.traced(create)(model="m", messages=[{"role": "user", "content": "q"}]).choices[0].message
    assert (message.content, message.reasoning_content) == (keys, "We need the porosity keys.")


def test_cli_help():
    out = subprocess.run([sys.executable, "-m", "welllogbench", "--help"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    for cmd in ("download", "setup-data", "serve", "run", "queue", "worker", "submit-file", "scores", "wells"):
        assert f"    {cmd} " in out or f"    {cmd}\n" in out, cmd
    r = subprocess.run([sys.executable, "-m", "welllogbench", "run", "--profile", "nope", "--run-dir", "/tmp/wlb_unit_nope",
                        "--mode", "eval"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode != 0 and "unknown profile" in r.stderr


def main():
    tests = [(k, v) for k, v in globals().items() if k.startswith("test_") and callable(v)]
    bad = 0
    for name, fn in tests:
        try:
            fn()
            print("PASS", name)
        except Exception:
            bad += 1
            print("FAIL", name)
            traceback.print_exc()
    print(f"{len(tests) - bad}/{len(tests)} unit tests passed")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
