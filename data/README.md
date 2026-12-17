# Data

Everything under `data/` except this file is downloaded from
[huggingface.co/datasets/EnergyAI-MBZUAI/WellLogBench](https://huggingface.co/datasets/EnergyAI-MBZUAI/WellLogBench) by `welllogbench download`
(set `WELLLOGBENCH_DATA` to keep it elsewhere). Benchmark version: **revised_4**.

The questions, reference answers and contexts are released under CC BY 4.0. The well data they were built from
(GeoLink, COSTA, Danish) keep their suppliers' terms and attributions: see
[THIRD_PARTY_DATA.md](../THIRD_PARTY_DATA.md).

```
data/
  benchmark/aligned_<basin>/qa_pairs_eval_<basin>[_aligned]/qa_pairs_{single_formation,multi_well,cross_formation}/*.json
  benchmark/splits.csv          public60 / private40 assignment of every question
  benchmark.jsonl               all questions in one flat file
  contexts_archives/            <basin>.tar.gz + SHA256SUMS (the 40 benchmark wells)
  contexts/<basin>/             unpacked by `welllogbench setup-data` (run by `download`)
  assets/                       frozen prompt templates of the WellLogLLM post-training (GRPO) layout
```

## benchmark/

One JSON list per basin, question type and category (hydrocarbon, lithology, numerical, permeability, porosity,
saturation). Record fields:

| Field | Meaning |
|---|---|
| `qa_id` | question id |
| `question` | the question (its whitespace-normalized text is the join key everywhere) |
| `well_name` | well (single / cross) or list of wells (multi) |
| `formation_info` / `formation/formations_info` | formation(s) the question is about, with depth range and thickness |
| `main_category`, `sub_category`, `source_category` | taxonomy (selects the category-specific prompt focus) |
| `reference_answer` | expert reference answer, **public60 only**: private40 records have no `reference_answer` key (held out for the leaderboard) |

| Basin | Single-Formation | Multi-Well | Cross-Formation | Wells | Depth unit |
|---|---|---|---|---|---|
| GeoLink | 221 | 197 | 249 | 20 | m |
| Danish | 50 | 32 | 55 | 5 | ft |
| COSTA | 76 | 195 | — | 15 | ft |

`splits.csv` (`qa_id, basin, type, category, question, split`): public60 = 646 questions, private40 = 429 questions.
`benchmark.jsonl` has one row per question (`qa_id`, `basin`, `question_type`, `category`, `sub_category`, `split`,
`question`, `well_name`, `formations`, `reference_answer`, null for private40).

## contexts/

Per-basin context JSONs produced by the Petrophys library from the LAS logs (lithology-interval statistics, flag analyses
and processing notes per well and formation). The prompts are built from them:

- `single_formation/<category>/<well>/<formation>/<formation>_<LITHOLOGY_GROUP>_<category>.json`: one file per lithology group;
- `cross_formation/<category>/<well>/<formation>.json` and `multi_well/<category>/<well>/<formation>.json`: all groups of a
  formation in one list (two-stage questions and the numerical judge);
- `curve_name_mapping.json`.

## assets/

`td3_gs480_prompt_assets.json`: per-category system prompts and log-unit blocks of the WellLogLLM post-training (GRPO) layout,
used by the `welllog-llm-grpo` profile.
