# The WellLogLLM page

`welllogbench ui` starts a page on your own computer for asking WellLogLLM about any well. You load a log file with
its formation tops, see what [Petrophys](https://welllogbench.com/petrophys/) computed from it, ask a question, and
watch the answer being built stage by stage.

![The page with a well loaded: Petrophys's log display of the Brent Group, and the question form](images/ui-well.png)

WellLogLLM answers in one pass. There is no agent and no loop:

| Stage | What happens | Shown on the page |
|---|---|---|
| 1. Interpretation | Petrophys interprets the log file (`petrophys.interpret`) | its log display, the steps it ran, its warnings, the values it used |
| 2. Contexts | Petrophys writes one document per category, formation and lithology group | the formations, each document, the command that wrote them |
| 3. Feature selection | the model reads the question and the names of the contexts' keys, and names the keys to keep (Dynamic Feature Selection) | the keys kept and left out, the model's reasoning |
| 4. Prompt | the post-trained prompt builder writes the prompt from the question and the kept keys' values | the prompt in full, its size |
| 5. Answer | the model answers | the reasoning and the answer as they are written |

A multi-well or cross-formation question does stages 3 to 5 as the benchmark does: the keys are selected once, one
analysis is written per well or per formation in parallel (stage 1), and one synthesis compares them (stage 2).

The page runs the repository's own commands: [`welllogbench wells context`](wells.md) writes the contexts and
`welllogbench wells ask` answers, with the same prompt drivers that produced the paper's results. The prompts are
the ones a command-line run sends.

## Start it

```bash
pip install -e ".[wells]"            # Petrophys >= 3.0
welllogbench download                # the post-trained prompt templates come with the benchmark data
welllogbench ui --endpoint http://localhost:8000/v1 --open
```

The page opens on `http://localhost:7870`. `--endpoint` is the OpenAI-compatible address of your model server, for
example a vLLM server started with [`welllogbench serve`](vllm.md); leave it out and connect the model in the page.

| Option | Meaning |
|---|---|
| `--endpoint URL` | the model server (or connect it in the page: **Model**, top right) |
| `--served-model-name NAME` | the model's name on that server, when the server lists more than one |
| `--profile NAME` | how the prompt is built: `welllog-llm-grpo` (default), `dfs` or `full-context` |
| `--tokenizer DIR`, `--max-model-len N` | exact prompt budgeting, as for `welllogbench run` |
| `--runs DIR` | where uploads, contexts and the questions asked are kept (default `./welllogbench-ui`) |
| `--port N`, `--host ADDR` | default `7870` on `127.0.0.1`: this computer only |
| `--allow-host NAME` | another host name the server answers to, behind a tunnel or a proxy |

The server reads the files whose paths you give it and answers only its own page. With `--host 0.0.0.0` anyone who
can reach the port can use it, so keep the default unless the network is yours.

## Connect a model

**Model** (top right) takes the server's address, lists its models, and lets you choose how the prompt is built:

| Profile | Use it for |
|---|---|
| WellLogLLM (`welllog-llm-grpo`) | WellLogLLM-7B or -3.7B: the post-trained prompt builder with Dynamic Feature Selection |
| `dfs` | any other model, with Dynamic Feature Selection |
| `full-context` | any other model, given the whole context |

With the WellLogLLM profile your server may list the model under any name: the page sends the name the server
lists.

## Add a well

**Add a well** has two steps. The first takes the files:

- **A log file**: LAS, or DLIS, CSV or TSV. Give its path on this computer or upload it. The page shows its depth
  range and curves as Petrophys reads them.
- **Formation tops**: a CSV or Excel table (formation, top depth). Questions are asked about a formation, so the
  well needs its tops. The layouts are Petrophys's
  [input templates](https://welllogbench.com/petrophys/docs/input_templates.html).
- **Lithology data**, if you have any: a table of lithology intervals, or a lithology-code curve of the file with its
  codebook. Without either, Petrophys uses the file's lithology log if it has one, else the lithology it solves from
  the logs.

The example wells are open data that comes with Petrophys, each with its formation tops: 30/6-5 from the North Sea,
COSTA wells that share the Kharaib-2, and others.

The second step is a check before Petrophys interprets the well. Two things are yours to settle:

1. **The rock domain**: clastic, carbonate or evaporite. It selects Petrophys's mineral solve, the matrix and the
   default cutoffs. Petrophys takes clastic when it is not told, so the page asks and chooses nothing for you.
2. **The values Petrophys will use**. Once the domain is chosen, Petrophys interprets the well, which takes a second
   or two, and the page lists by group the values it will use, from the file, the data and its defaults: the clay
   endpoints, the matrix, Rw and salinity, the saturation model and its exponents, the cutoffs, the temperatures.
   **Change** opens the settings at that group, and a value you set is marked as yours. Petrophys's notes about the
   well are underneath.

**Interpret the well** is available once the domain is chosen.

![The check before a well is interpreted: the rock domain, and the values Petrophys will use](images/ui-check.png)

The settings are every setting of `petrophys.interpret`, grouped (clay volume, porosity, formation water, saturation,
permeability, net pay, temperature, mud, lithology). Each shows its default; a value you set is used for the logs and
for the contexts alike.

![The interpretation settings, grouped, each with its default](images/ui-settings.png)

## What Petrophys did

A loaded well has four tabs.

- **Logs**: Petrophys's own log display (`petrophys.plot`) of the whole well, a formation or any depth window:
  lithology, gamma ray and hole, resistivity, density and neutron, sonic, porosity, saturation, permeability, rock
  quality, mineral volumes and flags.
- **What Petrophys did**: the steps it ran, in order. Each step shows its method, the curves it read and wrote,
  what it decided in its own words and its parameters; then Petrophys's warnings, the key results over the well, the
  steps it did not run with the reason, and the values it used. **Interpretation settings** on the well's card
  opens the settings with the values used for this well beside each default; **Interpret again** applies a change.
- **Formations**: the formations questions can be asked about, with their depths, how many lithology groups each
  has, and Petrophys's formation summary (net pay, PHIE, Sw, VCL).
- **Contexts**: for a formation and a category, the documents Petrophys wrote, one per lithology group. **Read**
  opens a document as it is. The tab also shows the command that wrote the contexts, which you can run yourself.

![What Petrophys did: the steps in order, each with the curves it read and wrote](images/ui-petrophys.png)

## Ask a question

Choose the question's type, its well and formation, and its category.

| Type | You choose | How it is answered |
|---|---|---|
| One formation (single-formation) | one well, one formation | one pass |
| Compare formations (cross-formation) | one well, two or more of its formations | one analysis per formation in parallel, then a synthesis |
| Compare wells (multi-well) | two or more wells, one formation they share | one analysis per well in parallel, then a synthesis |

The six categories are the benchmark's: hydrocarbon, lithology, numerical, permeability, porosity, saturation. Each
has sub-categories, which pick the guidance the prompt builder writes into the prompt. The page chooses the
sub-category from the question's words, as `welllogbench wells ask` does, and says which it chose; you can choose
it yourself. **Example questions** lists questions of each sub-category.

![The question form for a cross-formation question: the well, the formations to compare, the category](images/ui-question.png)

The wells of one question share a depth unit, and a formation compared across wells carries the same name in each
well's tops.

## The answer, stage by stage

![A single-formation question: the contexts, the keys kept, the prompt and the answer](images/ui-answer.png)

- **Petrophys contexts**: each formation as a strip of its lithology groups along depth, and how much of each rock
  it holds. The documents are listed underneath.
- **Dynamic Feature Selection**: for the curve statistics and for the analysis notes, the keys kept of those
  offered, the keys left out and the model's reasoning. When the prompt builder drops a name that is not a key of
  the contexts, or adds a key the question's guidance asks for, the card says so.
- **Prompt**: its size, and **Read the prompt** for the system and user messages exactly as sent. Every call has
  one: the two selections, each stage-1 analysis, the synthesis.
- **Answer**: the model's reasoning while it reasons, then the answer as it is written. When the run ends, the
  answer shown is the pipeline's own, cleaned as the benchmark's answers are.

![A cross-formation question: one analysis per formation, written in parallel, before the synthesis](images/ui-stages.png)

**Stop** ends a question. The questions asked are listed on the left and are kept in the `--runs` folder, so a
restarted server shows them again with their stages and prompts.

## What it writes

```
welllogbench-ui/
  uploads/                       the files you uploaded
  contexts/w<key>/               a well's data root, as `welllogbench wells context` writes it (kept: a well is interpreted once)
  questions/<id>/root/           the question's own data root: links to its wells' contexts
  questions/<id>/run/            the run directory of `welllogbench wells ask` (answers.jsonl, logs, the drivers' records)
  questions/<id>/events.jsonl    the trace: every prompt and reply
  questions/<id>/question.json   the question as the page shows it
```

## Tracing a run from the command line

The page reads a trace that any run can write. Set `WELLLOGBENCH_TRACE` to a file and every model call of
`welllogbench run` or `welllogbench wells ask` is written to it, one JSON object per line, and each reply is read
as a stream:

```bash
WELLLOGBENCH_TRACE=trace.jsonl welllogbench wells ask --data my_wells --category porosity --well 30_6-5 \
    --formation "BRENT GP" --question "How does effective porosity vary through the Brent Group?" \
    --profile welllog-llm-grpo --endpoint http://localhost:8000/v1 --run-dir runs/my_wells
```

| Line | Fields |
|---|---|
| `call` | `n`, `pid`, `model`, `served_as`, `messages` (role and content), `params` |
| `delta` | `n`, `pid`, the `reasoning` and `content` received since the last delta |
| `reply` | `n`, `pid`, `content`, `reasoning`, `finish_reason`, `usage`, `seconds`; or `error` |

The prompts are the ones an untraced run sends: only the transport differs. A server that does not stream is asked
again without streaming. `WELLLOGBENCH_SERVED_AS` sends another model name on the wire than the profile's own,
for a server that lists WellLogLLM under a name of its own.
