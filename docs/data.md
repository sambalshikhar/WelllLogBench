# Data

```bash
welllogbench download                       # latest version of huggingface.co/datasets/sambal/WellLogBench
welllogbench download --revision <tag>      # a pinned dataset version
WELLLOGBENCH_DATA=/big/disk/wlb welllogbench download   # keep the data outside the repository
```

`download` fetches `data/` from the dataset repository (benchmark, flat `benchmark.jsonl`, split file, context archives,
prompt assets) and runs `setup-data`, which verifies the archives against `SHA256SUMS` and unpacks the contexts
(about 1.5 GB unpacked). If you fetched the files yourself (`hf download sambal/WellLogBench --repo-type dataset
--local-dir . --include "data/*"`), run `welllogbench setup-data`; `--force` re-unpacks.

The layout and record fields are described in [data/README.md](../data/README.md), the sources of the well data and
their terms in [THIRD_PARTY_DATA.md](../THIRD_PARTY_DATA.md). Key points:

- The dataset also holds the 40 benchmark wells themselves in [`wells/`](https://huggingface.co/datasets/sambal/WellLogBench/tree/main/wells): the LAS files, the formation tables and
  the lithology codes the contexts were computed from (84 MB). `download` does not fetch them; use
  `hf download sambal/WellLogBench --repo-type dataset --include "wells/*" --local-dir .`

- 1,075 questions: 347 single-formation, 424 multi-well, 304 cross-formation; GeoLink 667, COSTA 271, Danish 137.
- `splits.csv` assigns each question to public60 (646) or private40 (429). Public records carry `reference_answer`;
  private records do not (the leaderboard scores them).
- Contexts are produced from the raw LAS logs by [Petrophys](https://welllogbench.com/petrophys/): lithology-aware statistics per
  well, formation and lithology group, with flag analyses and derived-log computation notes.
- The harness joins everything on the whitespace-normalized question text.

Reading the questions without the harness:

```python
from datasets import load_dataset
ds = load_dataset("sambal/WellLogBench", split="test")
public = ds.filter(lambda r: r["split"] == "public60")
```
