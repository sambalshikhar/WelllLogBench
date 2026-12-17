# Data

```bash
welllogbench download                       # latest version of huggingface.co/datasets/EnergyAI-MBZUAI/WellLogBench
welllogbench download --revision <tag>      # a pinned dataset version
WELLLOGBENCH_DATA=/big/disk/wlb welllogbench download   # keep the data outside the repository
```

`download` fetches `data/` from the dataset repository (benchmark, flat `benchmark.jsonl`, split file, context archives,
prompt assets) and runs `setup-data`, which verifies the archives against `SHA256SUMS` and unpacks the contexts
(about 1.5 GB unpacked). If you fetched the files yourself (`hf download EnergyAI-MBZUAI/WellLogBench --repo-type dataset
--local-dir . --include "data/*"`), run `welllogbench setup-data`; `--force` re-unpacks.

The layout and record fields are described in [data/README.md](../data/README.md), the sources of the well data and
their terms in [THIRD_PARTY_DATA.md](../THIRD_PARTY_DATA.md). Key points:

- The dataset also holds the 40 benchmark wells themselves in [`wells/`](https://huggingface.co/datasets/EnergyAI-MBZUAI/WellLogBench/tree/main/wells): the LAS files, the formation tables and
  the lithology codes the contexts were computed from (84 MB). `download` does not fetch them; use
  `hf download EnergyAI-MBZUAI/WellLogBench --repo-type dataset --include "wells/*" --local-dir .`

- 1,075 questions: 347 single-formation, 424 multi-well, 304 cross-formation; GeoLink 667, COSTA 271, Danish 137.
- `splits.csv` assigns each question to public60 (646) or private40 (429). Public records carry `reference_answer`;
  private records do not (the leaderboard scores them).
- Contexts are produced from the raw LAS logs by [Petrophys](https://welllogbench.com/petrophys/): lithology-aware statistics per
  well, formation and lithology group, with flag analyses and derived-log computation notes.
- The harness joins everything on the whitespace-normalized question text.

Reading the questions without the harness:

```python
from datasets import load_dataset
ds = load_dataset("EnergyAI-MBZUAI/WellLogBench", split="test")
public = ds.filter(lambda r: r["split"] == "public60")
```

## The derived logs

The contexts are statistics of logs that [Petrophys](https://welllogbench.com/petrophys/) derives from each well's LAS
file: clay volume, total and effective porosity, mineral volumes, water saturation, permeability, the net-reservoir
and net-pay flags. To get those derived logs for a benchmark well, interpret its LAS file from the dataset's [`wells/`](https://huggingface.co/datasets/EnergyAI-MBZUAI/WellLogBench/tree/main/wells) folder with
`petrophys.interpret` and the basin's context profile:

```python
import petrophys as pp                      # pip install "petrophys>=3.0.0"

r = pp.interpret("wells/geolink/las/30_6-5.las", context_profile="geolink")
r = pp.interpret("wells/costa/las/HW-3.las", context_profile="costa")
r = pp.interpret("wells/danish/las/elin-1.las", context_profile="danish",
                 formations="wells/danish/formation_tops.xlsx")

logs = r.well.to_dataframe()                # the measured and the derived curves, one row per depth
r.well.to_las("elin-1_interpreted.las")     # or as a LAS file
```

| Basin | `context_profile` | Also pass |
|---|---|---|
| GeoLink | `"geolink"` | nothing |
| COSTA | `"costa"` | nothing |
| Danish | `"danish"` | `formations=` the Danish tops workbook, `wells/danish/formation_tops.xlsx` |

The profile fixes every setting of the interpretation, so the logs are the ones the contexts were computed from: the
statistics of `r.well` over a context group's depths are that group's context statistics. A profile takes the LAS file
as it is in `wells/` and accepts no other setting.

## The formations

`petrophys.interpret` with a profile attaches no formations: it returns the logs of the whole well. The formations
come in when the contexts are written, from each basin's formation table:

| Basin | The formations come from | Passed as |
|---|---|---|
| GeoLink | the Norwegian Offshore Directorate's stratigraphic picks: `wells/geolink/NPD stratigraphic picks north sea.xlsx`, the workbook of the GeoLink release | `formations=` |
| COSTA | Petrophys itself: one reservoir interval per well, KHARAIB-2 (the same intervals are in `wells/costa/formations.csv`) | nothing |
| Danish | `wells/danish/formation_tops.xlsx` | `formations=` |

For a GeoLink well, Petrophys takes the well's picks that name a group, a formation or a member (`GP.`, `FM.`, `MB.`),
orders them by depth, and lets each run from its own top to the next deeper pick. The formation names of the contexts
are the names of the picks: in 30/6-5, for example, `BAAT GP. TOP`, `NESS FM. TOP` and `ETIVE FM. TOP`. Inside a
formation, the lithology groups come from the LAS file's `LITHOLOGY_GEOLINK` curve, named with the codebook
`wells/lithology_codes.xlsx`. Petrophys does not write GeoLink or Danish contexts without these two tables.

To write a basin's contexts from its files:

```python
pp.export_context("wells/geolink/las", "contexts/geolink", layout="package", context_profile="geolink",
                  formations="wells/geolink/NPD stratigraphic picks north sea.xlsx",
                  lithology_codes="wells/lithology_codes.xlsx")
pp.export_context("wells/costa/las", "contexts/costa", layout="package", context_profile="costa")
pp.export_context("wells/danish/las", "contexts/danish", layout="package", context_profile="danish",
                  formations="wells/danish/formation_tops.xlsx", lithology_codes="wells/lithology_codes.xlsx")
```

Checked with Petrophys 3.0.0 on GeoLink well 30/6-5: its 1,092 single-formation context files come out as the
benchmark's, file for file, except the statistics of the `ELECTROFACIES` curve in the 182 files of the numerical
category.
