# Qwen3.6-35B-A3B agent on Spider 2.0-DBT

A single-file tool-calling agent that drives a 5-bit quantized open-weight model
(Qwen3.6-35B-A3B, 35 B total / 3 B active params) on the
[Spider 2.0-DBT](https://spider2-sql.github.io) benchmark. Runs on a single
Tesla V100 32 GB; reproducible end-to-end from this folder.

## Result

| Track       | Tasks | Score      | Submission size |
|-------------|------:|-----------:|----------------:|
| Spider 2.0-DBT | 68 | **13 / 68 = 19.12 %** | 47 / 68 produced an output file; 21 / 68 ran out of steps |

The Spider 2.0-DBT [leaderboard](https://spider2-sql.github.io/) at the time of
submission has 13 published entries, all using closed-source backbones
(GPT-5, Claude Sonnet 4.5, o1-preview, o3, GPT-4.1, GPT-4o, …). 19.12 % places
this run between rank 7 (DAQUV_QUVI Agent, undisclosed backbone, 17.65 %) and
rank 8 (the reference Spider-Agent driven by Claude-3.7-Sonnet, 14.70 %). All
published Spider-Agent baselines on Claude-3.7 / o1-preview / GPT-4.1 / GPT-4o
score below this number. The original Spider 2.0 paper reports
Qwen2.5-72B at 5.22 % and DeepSeek-V2.5 at 2.53 % on the (pre-2025-05-22)
combined task; the present 19.12 % is the first reported open-weight number
specifically on the 68-task DBT split.

## What's in this folder

```
v19_publication/
├── README.md                ← you are here
├── agent.py                 ← single-file agent (~1100 lines)
├── requirements.txt
├── fetch_spider2.sh         ← clone Spider2 (examples + evaluator + gold) from upstream
├── reproduce.sh             ← run agent on all (or selected) tasks
├── eval.sh                  ← run the official scorer on results
├── notes/
│   └── methodology.md       ← design walk-through + ablations
└── results/
    ├── eval.log             ← stdout of evaluate.py on this submission
    ├── run_metadata.json    ← summary (per-task wall time, terminate output, score)
    ├── traces/              ← 68 per-task JSON traces (tool calls, summaries, errors)
    └── submission/          ← results_metadata.jsonl + per-task DuckDB outputs
```

The Spider 2.0 task data and evaluator are NOT bundled (they belong to
[xlang-ai/Spider2](https://github.com/xlang-ai/Spider2) and are 3.9 GB);
`fetch_spider2.sh` clones them on demand. The model weights are likewise
not bundled (~24 GB GGUF); they're downloaded once from Hugging Face.

## Quickstart

### Reproduce the submission

```bash
# 1. Python deps. llama-cpp-python must be built with CUDA; see requirements.txt.
pip install -r requirements.txt

# 2. Fetch the Spider 2.0 benchmark data into spider2_data/.
bash fetch_spider2.sh

# 3. Download the GGUF weights (~24 GB)
huggingface-cli download \
    unsloth/Qwen3.6-35B-A3B-GGUF Qwen3.6-35B-A3B-UD-Q5_K_M.gguf \
    --local-dir $HOME/models --local-dir-use-symlinks False

# 4. Run the agent on all 68 tasks. ETA ~16 h on a single V100 32 GB.
GGUF=$HOME/models/Qwen3.6-35B-A3B-UD-Q5_K_M.gguf bash reproduce.sh

# 5. Score the run.
bash eval.sh ./run
```

To run on a subset, pass `--instance_ids iid1,iid2,...` to `agent.py`:

```bash
python3 agent.py \
    --gguf_path $HOME/models/Qwen3.6-35B-A3B-UD-Q5_K_M.gguf \
    --run_dir ./quick_test \
    --instance_ids shopify001,quickbooks002
```

### Just re-score the shipped submission

```bash
bash fetch_spider2.sh       # needed for spider2_data/evaluation_suite/gold/
bash eval.sh results
```

Expected final line: `0.19117647058823528 13 68`.

## Hardware

| Resource | Used |
|----------|------|
| GPU      | 1× Tesla V100-SXM2 32 GB |
| GGUF size | 24 GB |
| KV cache | ~5 GB at n_ctx=40960 |
| Peak VRAM | ~28 GB |
| Peak context | 22 K / 40 K tokens (53 % of window) |
| Wall time (68 tasks) | ~16 h |

CUDA 12.x and a CUDA-built `llama-cpp-python` are required (CPU-only build
makes the run impractically slow).

## Agent design

See `notes/methodology.md` for the full design. In one paragraph:

> The agent runs a ReAct-style loop with five tools (`bash`, `local_db_sql`,
> `create_file`, `edit_file`, `terminate`). Each tool result is passed through
> a per-call summarizer sub-call to keep the visible context lean. Three
> mechanisms manage repeated tool calls: (1) **auto-raw** — the second
> identical call skips the summarizer and exposes the raw observation
> verbatim, so exact column names / errors survive summary lossiness; (2)
> **raw TTL** — raw blocks are replaced with a short placeholder after 3
> steps; (3) **repeat-reject (soft)** — a 3rd identical call is blocked with
> a 3-retry "do something different" prompt that won't kill the task. An
> ephemeral step counter / wind-down warning is rendered fresh into the
> system prompt at every turn so the model knows how many steps it has left;
> on the final step the tool list is restricted to `terminate` only.

## Result integrity / sandbox notes

The agent runs `bash` and `local_db_sql` through Python `subprocess.run(cwd=workspace)`
without further sandboxing. The shell can in principle escape the workspace
with `..` or absolute paths, which means an adversarial model could read
the gold answers if they sit elsewhere on the same filesystem. Concretely,
if `spider2_data/evaluation_suite/gold/<iid>/<dataset>.duckdb` is visible
to the same process, a `find / -name "*.duckdb"` or `cat ../../...` from the
agent would surface it.

We audited the 68 trajectories of this run for that pattern:
- 66 trajectories never used `../` paths, `find /`, or any reference to
  the gold/evaluation_suite paths.
- 2 attempts (in `tpch002`, which **failed**) did `find /` looking for
  TPCH data — they did surface gold paths in the raw output, but the
  summarizer scoped the relevant info to `examples/` only and the task
  ultimately failed to terminate. **No passed task used external paths.**

For a future run you have three options to fully close this off:
1. Run the agent inside a container with `gold/` mounted nowhere (cleanest).
2. Use `firejail`/`bwrap` to lock `cwd` to the workspace.
3. Move `spider2_data/evaluation_suite/gold/` to a parent directory outside
   anything reachable from `workspaces/<iid>/`, and reconfigure `eval.sh`
   to point at that location. This is the minimal change.

The shipped 13/68 score on this submission is **not affected** by the
sandbox gap — the passing trajectories don't touch gold paths — but a
production setup should still close the gap.

## License

- Agent code (`agent.py`) and the rest of this folder: MIT.
- Spider 2.0 benchmark data fetched by `fetch_spider2.sh`: Apache 2.0
  ([xlang-ai/Spider2](https://github.com/xlang-ai/Spider2)).
- Qwen3.6-35B-A3B weights (not bundled): Alibaba Qwen license — see the
  model card on Hugging Face.

## Citation

If you use this work please cite the Spider 2.0 paper (Lei et al., ICLR 2025,
[arXiv:2411.07763](https://arxiv.org/abs/2411.07763)) and link this folder.
