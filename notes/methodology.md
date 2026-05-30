# Methodology

This document describes the agent design end-to-end. The implementation is in
`../agent.py`; this writeup explains why each piece is there.

## 1. Setting

**Spider 2.0-DBT** ([Lei et al., ICLR 2025](https://arxiv.org/abs/2411.07763))
is a benchmark of 68 *repository-level* data-engineering tasks. Each task ships
as a partially-implemented dbt project; the agent must read the YAML schema
files, write/edit `.sql` models, run `dbt run`, and terminate with the
resulting DuckDB file. Scoring is binary per task — the official evaluator
runs `duckdb_match` between the agent's tables and the gold's on specific
columns and rows.

Why open-weight: the published baselines on the DBT track use only
closed-source backbones (Claude Sonnet, GPT-4 / o-series, GPT-5).
[Section 3.5 of the Spider 2.0 paper](https://arxiv.org/abs/2411.07763) notes
that on the pre-2025-05-22 combined Spider 2.0 setting open-weight models
score 2–6 %. We wanted to know how a single-GPU quantized model would do on
the current DBT split.

**Hardware constraint.** 1 × Tesla V100-SXM2 32 GB. This fits a 5-bit
quantized 35 B-class model with a 40 K-token KV cache but leaves no
headroom for a multi-model setup. The agent therefore drives **one model**
through both the agent loop and the per-tool summarizer.

## 2. Agent loop

ReAct-style. Each turn the agent sees the system prompt + initial workspace
listing + a history of "Results: ..." user messages + an ephemeral
step-counter reminder. It emits one or more `<tool_call>` blocks in Qwen
native XML, the runner executes them in order, then loops.

Five tools:

| Tool | Side effect | Why included |
|------|-------------|--------------|
| `bash` | shell in workspace | `cat`, `grep`, `find`, `dbt run`, `dbt deps`, … |
| `local_db_sql` | DuckDB / SQLite query | schema exploration, sanity checks |
| `create_file` | new file | for new model files |
| `edit_file` | overwrite file | for fixing model files |
| `terminate` | end task with output filename | required terminator |

`bash` and `local_db_sql` also take an optional `raw: boolean` argument
(see §4).

## 3. Per-tool summarizer

The raw output of a tool call can be enormous (e.g. `cat models/shopify.yml`
returns 40 KB). Putting that into history blows up the KV cache and slows
down every subsequent turn. So each non-terminate tool's raw output is
**routed through a sub-call** to the same model with a one-shot
"summarizer" system prompt and a single `save_information(info: str)` tool.
Only the resulting short note enters the main history.

The summarizer is given:
- the agent's full visible conversation so far (system + history),
- the specific tool call (with the agent's stated `purpose`),
- the raw observation (truncated to 8 KB).

It's instructed to flag redundancy (matches prior info → "redundant — same
as step X") and gaps (yaml model exists but no `.sql` file → "GAP: missing
models/X.sql"). These cues nudge the agent toward action rather than more
exploration.

`purpose` is a required parameter on `bash` and `local_db_sql` precisely so
the summarizer has a scoped objective. We found early on that without
`purpose`, summaries were too generic ("the bash command listed files") and
the agent learned almost nothing useful from them.

## 4. Three repeat-call mechanisms

Real-time observation across hundreds of trajectories: the model frequently
re-reads the same file 3–8 times. Sometimes that's because the summarizer
lost a critical detail (a column name, an exact error message); sometimes
it's just hesitation to commit to writing a model. We need to handle the
first case (let the model recover lost info) without rewarding the second
(stop the model from spinning).

### 4.1 Auto-raw

**Mechanism.** The runner keeps a counter per `(tool_name, args)` signature
(ignoring `purpose` and `raw`, the only fields that don't change semantics).
On the 2nd identical call the summarizer is **skipped** and the raw
observation is inserted into history verbatim, tagged with `[raw, step N] …
[/raw]`. The Results message gets a `[raw=auto]` annotation.

**Why this works.** It costs nothing on the agent's side (no API change) and
recovers the exact strings that summaries tend to paraphrase away.
Empirically, agents that explore for many steps still produce correct
`create_file` calls more reliably when the raw schema is in the context for
at least one turn before they commit.

### 4.2 Raw TTL

**Mechanism.** A raw block is replaced with a short placeholder
`[raw from step N — expired (X chars dropped)]` after `RAW_TTL_STEPS=3`
steps. The placeholder takes ≈25 tokens vs the original 5 K – 40 K.

**Why this works.** Without TTL, even 2–3 auto-raw events back-to-back can
push context past 60 % of the window, slowing inference and risking
OOC. With TTL=3 the average peak context across 68 tasks was 16.4 K / 40 K
(40 %).

### 4.3 Repeat-reject (soft)

**Mechanism.** A 3rd identical call is *rejected*: the step is retried up
to `MAX_ATTEMPTS_PER_STEP=3` times, each time with the model seeing its
own rejected attempt + an error message that says "you already saw this
twice; do something different." If all 3 retries are repeats, the step
issues a synthetic Results message ("no tools executed at this step. … For
your next step, do something DIFFERENT") and the loop continues (it does
NOT abort the task).

**Why soft.** An earlier ("v18") version aborted the whole task on triple
reject. We saw that this killed tasks where the agent was actually close
to a working solution — it just got stuck in a momentary loop. Soft pass
lets the task survive a bad step.

### 4.4 Interaction: TTL ↔ repeat counter

A subtle bug surfaced early: with raw TTL, an agent that re-reads a file
3 times across a 10-step task is *now legitimately* refreshing stale
context — and we shouldn't reject it. The fix: when a raw block expires
from history, the corresponding `(sig, step)` entry stops counting toward
the repeat ceiling. So the agent can re-issue a call any time TTL_STEPS
have elapsed since the previous raw event for that signature, getting a
fresh raw result.

This is small but important — it converts the repeat counter from
"absolute call count" to "calls currently providing info in context",
which matches the real cost of repetition.

## 5. Ephemeral reminders

Three reminder variants are rendered fresh into the system prompt at each
turn (the user has no idea this happens, the reminders are not stored in
history):

- **Default** (≥ 5 steps remaining): "Steps remaining: N. Tip: you can emit
  multiple tool calls in one turn. Don't over-explore."
- **Wind-down** (2–4 steps remaining): "WIND-DOWN: you have N working steps
  left. Finalize NOW: if your dbt models aren't written and run yet, do it
  in these remaining working steps."
- **Last step**: "THIS IS YOUR LAST STEP. You MUST include `terminate`."

The reminder is also appended to retry error messages — so when the agent
fails on the last step and gets a retry prompt, the WIND-DOWN urgency is
present in both places it can see it.

## 6. Last-step terminate enforcement

The Qwen3.6 chat template includes a built-in instruction in the
`<IMPORTANT>` block of the system prompt: *"If there is no function call
available, answer the question like normal."* On the final step we want the
model to commit to `terminate` even if it's tempted to write a refusal-style
text response.

The runner handles this two ways:
1. **Restrict the tool list** to just `terminate` on the last step. The
   chat template now sees exactly one function available, removing the
   ambiguity that triggers the "answer normally" fallback.
2. **Retry on no-terminate.** If the model still emits a non-terminate
   call or no tool call on step `max_steps`, the runner retries up to 3
   times with an explicit "you MUST include terminate" error.

The combination terminates 47 / 68 tasks; the remaining 21 / 68 fail to
emit `terminate` even after 3 retries (and we count them as MISSING in
submission).

## 7. Decisions we made and why

A grab-bag of smaller choices that affected scores in informal probes:

- **Thinking on.** `enable_thinking=True` in the chat template, allowing
  `<think>` blocks before tool calls. Probes without thinking consistently
  scored lower; specifically the model committed to wrong table names
  more often without a planning phase.
- **Multi-tool per turn.** Allowed — and frequently used. A common pattern
  is `cat A.yml; cat B.yml; ls models/intermediate/` in one turn, all
  emitted as three `<tool_call>` blocks. Tools run sequentially, state
  changes from earlier calls are visible to later ones.
- **No assistant placeholder in history.** Some earlier iterations stored
  a synthetic "I'm running the planned tools" assistant turn between Results
  messages. The model **imitated** it verbatim on subsequent turns
  (producing no tool calls). Removing the placeholder fixed this.
- **No retry-on-malformed-tool-call.** If the model emits
  `<tool_call><function=NAME>info="VALUE"</function></tool_call>` (missing
  `<parameter=info>` tag — observed in some summarizer outputs), the
  runner tries a fallback `KEY="VALUE"` regex before declaring "no tool
  calls."

## 8. What's NOT in v19

Documented here as future work / known-out-of-scope:

- **No multi-LLM setup.** A larger "planner" + this "executor" combo would
  likely help — many failure modes look like semantic-vs-schema confusion
  (the agent writes a join that matches the YAML but not the data
  semantics). Two models would fit in a single A100 80 GB; not in this V100.
- **No `dbt deps` autopilot.** When the workspace's `dbt_packages/<x>`
  ships incomplete (the case for chinook, inzight, qualtrics) the agent
  has to figure out the missing `dbt deps` step itself. It does, sometimes —
  but a pre-flight that detects empty dbt_packages dirs and runs `dbt deps`
  would save ~3-5 wasted exploration steps per such task.
- **No automatic terminate gate.** A natural extension: refuse `terminate`
  unless the agent's last `dbt run` returned without errors. We saw cases
  where the agent terminated with no dbt run done at all, guaranteeing eval
  failure. Adding a gate would force at least an attempt.
- **No long-horizon memory.** With `max_steps=40` and a 40 K window, the
  agent's visible history is everything since step 1. For tasks needing
  > 40 steps (some of the harder ones), there's no compaction beyond the
  per-tool summarizer.
