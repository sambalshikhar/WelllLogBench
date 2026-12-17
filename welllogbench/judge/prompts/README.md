# Judge prompts

Every judge request is one system prompt plus one user message. Both are text files here, sent exactly as stored (no
stripping). `{name}` placeholders in the user templates are filled by `welllogbench/judges.py` (via `core.render`, a
single pass, so answer text containing braces is left as it is).

| Judge | System prompt | User template | Placeholders |
|---|---|---|---|
| Reference (Qwen4-35B-A3B; GPT-5 in the paper), all question types | `reference_system.txt` | `reference_user.txt` | `question`, `ground_truth`, `llm_response` |
| Numerical, single-formation | `numerical_single_system.txt` | `numerical_single_user.txt` | `question`, `ground_truth`, `reference_label`, `reference`, `llm_response` |
| Numerical, multi-well / cross-formation (one request per well or formation) | `numerical_crossmulti_system.txt` | `numerical_crossmulti_user.txt` | `label`, `question`, `context`, `answer` |

What fills the placeholders:

- `ground_truth`: the question's `reference_answer`.
- Single-formation `reference`: the formation's context statistics restricted to the statistics the answer used (its
  selected feature keys, else the full context), trimmed to the judge's 120K-token budget; `reference_label` is
  `Truncated Reference Context`.
- Multi/cross `label`: `<formation> (well <well>)` for the unit being checked; `context`: that unit's per-lithology-group
  depths, thickness, lithology distribution and log statistics (minimum, maximum, mean, median), capped at 9,000
  characters; `answer`: the final (stage-2) answer, capped at 12,000 characters. The question's score is the mean over
  its units.

The reference system prompt begins with a blank line; that is how it was sent in the published runs.
