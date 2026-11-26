# Your own wells

WellLogLLM answers questions about any well whose logs [Petrophys](https://welllogbench.com/petrophys/) can read. Petrophys
turns the raw logs into the same structured context the benchmark is built on, your questions are written in the
benchmark's own record format, and the same pipeline answers them: the same prompt builders, the same Dynamic Feature
Selection and, for multi-well and cross-formation questions, the same two-stage answer and synthesis.

| Step | Command | Output |
|---|---|---|
| 1. Contexts | `welllogbench wells context my_logs/ --out my_wells --formations tops.csv` | a data root in the benchmark's layout |
| 2. Questions | `welllogbench wells add --data my_wells ...` (or `ask`, which also answers) | records in the benchmark's format |
| 3. Answers | `welllogbench wells ask ... --profile welllog-llm-grpo --endpoint URL` | `<run-dir>/answers.jsonl`, printed |

Install the optional Petrophys dependency first:

```bash
pip install -e ".[wells]"            # Petrophys >= 3.0
```

## 1. Contexts from your logs

```bash
welllogbench wells context my_logs/ --out my_wells --name myfield \
    --formations formation_tops.csv --lithology lithology_intervals.csv \
    --setting rw=0.07 --setting rw_meas_temp="230 degF"
```

- `my_logs/` is a folder of LAS files (or one file; `--pattern "*.dlis"` for DLIS, `--depth-unit m` for CSV or TSV).
- `--formations` are the formation tops (a `well` column when they cover several wells), `--lithology` optional lithology
  intervals, `--lithology-codes` the codebook of a lithology-code curve. Their layouts are Petrophys's
  [input templates](https://welllogbench.com/petrophys/docs/input_templates.html). Without tops, each well is one interval;
  `--zones` takes your own intervals instead of formations.
- `--setting NAME=VALUE` passes any [interpretation setting](https://welllogbench.com/petrophys/docs/workflows.html#settings) of
  `petrophys.interpret` (repeatable). Give Rw with the temperature it was measured at when you know it: water saturation and
  everything that depends on it follow from it.
- `--name` is the basin name of these wells in the data root (default `mywells`).

The command interprets each well with Petrophys (`petrophys.export_context(..., layout="package")`) and writes:

```
my_wells/contexts/myfield/single_formation/<category>/<well>/<formation>/<formation>_<LITHOLOGY>_GROUP_<n>_<category>.json
my_wells/contexts/myfield/multi_well/<category>/<well>/<formation>.json
my_wells/contexts/myfield/cross_formation/<category>/<well>/<formation>.json
my_wells/benchmark/aligned_myfield/basin.json          # depth unit, wells and formations (with their depth ranges)
my_wells/assets/                                        # the post-trained prompt templates
```

The single-formation files are Petrophys's context package for the six categories (hydrocarbon, lithology, numerical,
permeability, porosity, saturation): one JSON per well, formation and lithology group. A formation's multi-well and
cross-formation context is its lithology-group documents in depth order, the rule the benchmark's own contexts follow
(checked on 780 benchmark files across the three basins: all identical). All wells of a data root share one depth unit;
Petrophys keeps each well's own, so put wells logged in metres and in feet in separate data roots.

`welllogbench wells list --data my_wells` shows the wells, formations and questions of a data root. A formation's name is
its folder's: Petrophys names folders safely for every file system (a tops name `BRENT GP.` becomes `BRENT GP`), and the
documents and file names are given the same name, as the prompt builders expect.

## 2. Questions

A question names its category, its type and where it applies:

| Type | Needs | Example |
|---|---|---|
| `single` (default) | `--well`, `--formation` | How does effective porosity vary through the Brent Group? |
| `multi` | `--wells` (two or more), `--formation` | Compare net pay in the Brent Group across the three wells. |
| `cross` | `--well`, `--formations` (two or more) | Compare water saturation between the Brent and Dunlin groups. |

```bash
welllogbench wells add --data my_wells --category porosity --well 30_6-5 --formation "BRENT GP" \
    --question "How does effective porosity vary through the Brent Group, and which intervals have the best porosity?"
welllogbench wells add --data my_wells --questions my_questions.jsonl
```

A questions file holds one JSON object per line with the same fields: `question`, `category`, `type`, `well` or `wells`,
`formation` or `formations`, and optionally `sub_category` and `reference_answer`.

Each question also carries the main category and sub-category of the category map the drivers use (they set the
answer's focus). Without `--sub-category`, the sub-category whose name and example questions share the most words with
your question is chosen, and the command prints it; `welllogbench wells list --categories single porosity` lists the
sub-categories of a type and category. Names of wells and formations are checked against the data root, with the closest
matches suggested.

## 3. Answers

Serve WellLogLLM (see [vllm.md](vllm.md); on NVIDIA GPUs the configs in `configs/vllm/nvidia/`), then:

```bash
welllogbench serve --vllm-config nvidia/k2-horizon-7b-grpo --model models/k2-horizon-7b-grpo --port 8000

welllogbench wells ask --data my_wells --category saturation --type cross --well 30_6-5 \
    --formations "BRENT GP" "DUNLIN GP" \
    --question "Compare water saturation and hydrocarbon potential between the Brent and Dunlin groups." \
    --profile welllog-llm-grpo --endpoint http://localhost:8000/v1 --tokenizer models/k2-horizon-7b-grpo \
    --run-dir runs/my_wells
```

`ask` adds the question and answers it, printing the answer; answers accumulate in `<run-dir>/answers.jsonl` (one run
directory per data root). To answer every question of a data root at once, run the usual command on it:

```bash
welllogbench run --data my_wells --profile welllog-llm-grpo --mode infer --endpoint http://localhost:8000/v1 \
    --tokenizer models/k2-horizon-7b-grpo --run-dir runs/my_wells
```

The `full-context` and `dfs` profiles answer the same questions with any other model (`--served-model-name`), so you can
compare models on your own wells.

## Judging your own questions

A question added with `reference_answer` (`--reference-answer` on the command line) is judged like a public benchmark
question:

```bash
welllogbench run --data my_wells --run-dir runs/my_wells --mode eval --numerical-endpoint http://localhost:8001/v1
```

See [scoring.md](scoring.md) for the judges.
