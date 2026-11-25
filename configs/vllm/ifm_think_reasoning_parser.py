# vLLM reasoning-parser plugin for K2-Horizon. The model's chat template ends the generation prompt with
# '<ifm|think>\n' (reasoning_effort=high, the template default) and the model closes reasoning with '</ifm|think>'
# (single tokens 250029 / 250030). Same semantics as vLLM's deepseek_r1 parser (start token may be in the prompt;
# no end token -> everything is reasoning, content empty). Loaded with --reasoning-parser-plugin <this file>
# --reasoning-parser ifm_think. Only the high-effort tags are handled (medium/low use <ifm|think_fast[er]>).
from vllm.reasoning import ReasoningParserManager
from vllm.reasoning.deepseek_r1_reasoning_parser import DeepSeekR1ReasoningParser


@ReasoningParserManager.register_module("ifm_think")
class K2HorizonReasoningParser(DeepSeekR1ReasoningParser):
    @property
    def start_token(self) -> str:
        return "<ifm|think>"

    @property
    def end_token(self) -> str:
        return "</ifm|think>"
