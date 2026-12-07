# The WellLogLLM page

`welllogbench ui` starts a page on your own computer for asking WellLogLLM about any well. It works as a
conversation: you upload a LAS file, the page checks it and asks what it needs, you see what
[Petrophys](https://welllogbench.com/petrophys/) computed from the logs, and then you ask questions and watch each
answer being built.

![A conversation: the well's card with the log viewer, and the question box under it](images/ui-well.png)

<sub>The pictures on this page show example well 30/6-5: GeoLink data, provided by GEOLINK under NLOD 2.0. The example
wells ship with Petrophys; their notices are in [THIRD_PARTY_DATA.md](../THIRD_PARTY_DATA.md).</sub>

WellLogLLM answers in one pass. There is no agent and no loop:

| Stage | What happens | Shown on the page |
|---|---|---|
| 1. Interpretation | Petrophys interprets the LAS file (`petrophys.interpret`) | the logs in a viewer, the steps it ran, its warnings, the values it used |
| 2. Contexts | Petrophys writes one document per category, formation and lithology group | the formations, each document, the command that writes them |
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
| `--endpoint URL` | the model server (or connect it in the page: **Model**, bottom left) |
| `--served-model-name NAME` | the model's name on that server, when the server lists more than one |
| `--profile NAME` | how the prompt is built: `welllog-llm-grpo` (default), `dfs` or `full-context` |
| `--tokenizer DIR`, `--max-model-len N` | exact prompt budgeting, as for `welllogbench run` |
| `--runs DIR` | where uploads, contexts, conversations and the questions asked are kept (default `./welllogbench-ui`) |
| `--port N`, `--host ADDR` | default `7870` on `127.0.0.1`: this computer only |
| `--allow-host NAME` | another host name the server answers to, behind a tunnel or a proxy |

The server answers only its own page. With `--host 0.0.0.0` anyone who can reach the port can use it, so keep the
default unless the network is yours.

**Model** (bottom left) takes the server's address, lists its models, and lets you choose how the prompt is built:

| Profile | Use it for |
|---|---|
| WellLogLLM (`welllog-llm-grpo`) | WellLogLLM-7B or -3.7B: the post-trained prompt builder with Dynamic Feature Selection |
| `dfs` | any other model, with Dynamic Feature Selection |
| `full-context` | any other model, given the whole context |

With the WellLogLLM profile your server may list the model under any name: the page sends the name the server
lists.

## A conversation

The left side lists your conversations. **New conversation** starts one. A conversation holds one or more wells
and the questions you asked about them; it is kept in the `--runs` folder, so it is there again after a restart.

![A new conversation: drop a LAS file, or try an example well](images/ui-upload.png)

### Setting up a well

A conversation starts by uploading a LAS file (DLIS, CSV and TSV logs are read too), or by choosing an example
well or a well you set up before. The page then asks for what it needs, one thing at a time, and checks each file
as it comes in:

1. **The LAS file.** The page says what it read: the well, its depth range and its curves, and whether the file
   carries a lithology log.
2. **The formation tops**, or **I have no tops**. Without tops the whole logged interval is one unit to ask about.
3. **The lithology**, if you have it: a table of lithology intervals, or a lithology-code curve of the LAS file
   with its codebook. When the LAS file carries a lithology log, Petrophys uses it unless you give your own. With
   none of these, Petrophys works the lithology out from the logs with its mineral solver, and the page says so.
4. **The reservoir type**: clastic, carbonate or an evaporite section. It selects Petrophys's mineral solver, the
   matrix and the default cutoffs. Petrophys takes clastic when it is not told, so the page asks and chooses nothing
   for you.
5. **The settings.** Petrophys interprets the well with your choices, which takes a second or two, and the page
   lists by group the values it will use, from the LAS file, the data and its defaults: the clay endpoints, the
   matrix, Rw and salinity, the saturation model and its exponents, the cutoffs, the temperatures. **Change** opens
   the settings at that group, and a value you set is marked as yours.

![The lithology, the reservoir type and the settings, asked in turn](images/ui-setup.png)

### When a file is wrong

Each table is read by Petrophys against the well before anything is interpreted. When it cannot be used, the page
says why in Petrophys's words, shows how the table should look, and asks for it again:

![A tops table whose depths are in feet for a log in metres: refused, with the reason and the layout](images/ui-check.png)

| What is wrong | What the page says |
|---|---|
| The depths miss the logged interval, for example feet for a log in metres | none of the rows overlaps the logged interval, and the unit they would fit in; add a `depth_unit` column, which Petrophys converts |
| Only some rows lie in the logged depths | how many, as a caution; the others cannot be asked about |
| A column is missing, or the file is no table | the columns missing and the columns expected |
| A depth is not a number, or a top lies below its base | the row |
| The table covers several wells and has no rows for this one | the wells it has rows for |
| Lithology intervals overlap | the row |
| A rock name Petrophys does not know | the name, kept for display |

The layouts, each with Petrophys's template to download from the page:

| Table | Columns | Notes |
|---|---|---|
| Formation tops | `formation_name`, `top_depth` | CSV or Excel. Depths in the LAS file's depth unit. `bottom_depth` is optional; add a `well` column when one table covers several wells. Other common headers are recognised, and the page says how it read them |
| Lithology intervals | `top`, `bottom`, `lithology` | CSV or Excel. One row per interval |
| Lithology codebook | `code`, `lithology` | CSV or Excel. Only when the curve's codes are not Petrophys's own |

Files are uploaded and shown by name. The example wells are open data that comes with Petrophys: North Sea wells,
the COSTA wells, which share the Kharaib-2, and two Taranaki wells. Each comes with its formation tops: 30/6-5 with
the table Petrophys ships, the other North Sea wells with the Norwegian Offshore Directorate's picks, which the page
carries.

## The well's card

Once interpreted, the well appears in the conversation as a card with four tabs. It says how the well was
interpreted (the reservoir type) and where the lithology came from. When no lithology was uploaded and the LAS file
has no lithology log, it says that Petrophys worked the lithology out with its mineral solver.

### Logs

![The log viewer on the whole screen: lithology and formations, the measured logs, Petrophys's results, the mineral volumes and the flags](images/ui-viewer.png)

The logs are drawn in a viewer you can move through. The tracks are Petrophys's own display layout: lithology and
formations, gamma ray and hole, resistivity, density and neutron, sonic, porosity, saturation, permeability, rock
quality, mineral volumes and the net flags, with core points where the LAS file has them.

| To | Do |
|---|---|
| Go to a formation | choose it under **Go to**, or click it in the formations column |
| Move along depth | drag the logs, or click the strip on the left, which shows the whole well |
| Zoom | **+** and **−**, double-click, or Ctrl + scroll; **Fit** shows the whole well |
| Read values | point at a track: its curves' values at that depth are shown above, with the formation and the lithology |
| Add or remove curves | **Curves** lists every curve of the well, measured and computed, and lets you change a scale |
| Use the whole screen | **Full screen** |
| Get a picture | **Picture** opens the depth window as drawn by Petrophys (`petrophys.plot`) |

### What Petrophys did, formations, contexts

**What Petrophys did** lists the steps it ran, in order. Each step shows its method, the curves it read and wrote,
what it decided in its own words and its parameters; then Petrophys's warnings, the key results over the well, the
steps it did not run with the reason, and the values it used.

![What Petrophys did: the steps in order, each with the curves it read and wrote](images/ui-petrophys.png)

**Formations** lists the formations questions can be asked about, with their depths, how many lithology groups each
has, and Petrophys's formation summary (net pay, PHIE, Sw, VCL). **Contexts** shows, for a formation and a category,
the documents Petrophys wrote, one per lithology group; **Read** opens a document as it is. The tab also shows the
command that writes the same contexts from the command line.

**Interpretation settings** on the card opens every setting of `petrophys.interpret`, grouped, each with its default
and the value used for this well; **Interpret again** applies a change. **Remove** takes the well out of the
conversation.

![The interpretation settings, grouped, each with its default and the value used for this well](images/ui-settings.png)

## Asking

The question box sits at the bottom of the conversation. Its first line is the kind of question, and the rows
under it show what that kind takes.

![The question box: the kind of question, the well, the formations to compare, the category](images/ui-question.png)

| Kind | It asks about | You choose |
|---|---|---|
| **One formation** (single-formation) | one formation of one well | the well, its formation, a category |
| **Compare formations** (cross-formation) | two or more formations of one well | the well, then the formations: every formation of the well is in the row, and a click puts one in or out |
| **Compare wells** (multi-well) | one formation across two or more wells | the wells, and a formation they share. **+ Add a well** sets up another well as the first was |

The line beside the kinds says what is still to choose. When nothing is, it says how the question will be answered:
in one pass, or as one analysis per formation or per well in parallel followed by a synthesis.

**Thinking in feature selection** (WellLogLLM profile) is a slider with the three levels of the model's chat
template: low, medium, high. It sets how long the model reasons while it chooses the context keys to keep. The page
uses low, which takes a second or two for each selection; high is the level of the published runs. The answer is
always written at the high level, as in the benchmark.

The six categories are the benchmark's: hydrocarbon, lithology, numerical, permeability, porosity, saturation.
Within a category the pipeline reads the question's topic from its words, as `welllogbench wells ask` does, and
that picks the guidance the prompt builder writes into the prompt; the answer's first card says how the question
was read. **Example questions** lists questions of the category, filled with your formations and wells.

The wells of one question share a depth unit, and a formation compared across wells carries the same name in each
well's tops. Each question is answered on its own: the model is not given the earlier questions of the conversation.

## The answer, stage by stage

![A question and its answer: the contexts, the keys kept, the prompt and the answer](images/ui-answer.png)

- **Petrophys contexts**: each formation as a strip of its lithology groups along depth, and how much of each rock
  it holds. The documents are listed underneath, and the card says where the lithology came from.
- **Dynamic Feature Selection**: for the curve statistics and for the analysis notes, the keys kept of those
  offered, the keys left out and the model's reasoning. When the prompt builder drops a name that is not a key of
  the contexts, or adds a key the question's guidance asks for, the card says so.
- **Prompt**: its size, and **Read the prompt** for the system and user messages exactly as sent. Every call has
  one: the two selections, each stage-1 analysis, the synthesis.
- **Answer**: the model's reasoning while it reasons, then the answer as it is written. When the run ends, the
  answer shown is the pipeline's own, cleaned as the benchmark's answers are.

![Two formations compared: one analysis per formation, written in parallel, before the synthesis](images/ui-stages.png)

**Stop** ends a question. When you come back to a conversation, each earlier answer is shown with how it was
built folded under one line.

## What it writes

```
welllogbench-ui/
  uploads/                       the files you uploaded
  contexts/w<key>/               a well's data root, as `welllogbench wells context` writes it (kept: a well is interpreted once)
  conversations/<id>.json        a conversation: its wells (their inputs) and its questions, in order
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
again without streaming. A reply whose reasoning the server left in the text (it ends at the model's end-of-reasoning
tag) is handed on with the two apart, in `reply` as well. `WELLLOGBENCH_SERVED_AS` sends another model name on the wire than the profile's own,
for a server that lists WellLogLLM under a name of its own.
