# Results

This folder is the *shipped submission* — re-running `bash ../eval.sh .` from
the parent folder reproduces the final score (13 / 68 = 19.12 %).

## Layout

```
results/
├── README.md                 ← this file
├── eval.log                  ← stdout of the official evaluator on this submission
├── run_metadata.json         ← per-task summary (terminate output, wall time, score)
├── submission/
│   ├── results_metadata.jsonl   ← one line per task; `answer_or_path` is the file or "MISSING"
│   └── <iid>/<dataset>.duckdb   ← agent's output file (for the 47/68 that terminated)
└── traces/
    └── <iid>.json            ← step-by-step trace of the agent's run on that task
```

## How to read a trace

Each `traces/<iid>.json` contains:

```jsonc
{
  "instance_id": "shopify001",
  "workspace": "/path/to/workspace",
  "totals": {
    "prompt_tokens": ..., "completion_tokens": ...,
    "api_calls": ..., "wall_time": ..., "peak_prompt_tokens": ...
  },
  "trace": [
    {
      "step": 1,
      "tool_calls": [{"name": "bash", "args_short": {"code": "ls -la", ...}}, ...],
      "executed": 3,
      "raw_responses": [...],        // 500-char head of each raw obs
      "summaries":   [...],          // 500-char head of each summary
      "n_attempts": 1,
      "ephemeral_attempts": null,    // or [{"text": ..., "error_kind": "..."}]
      "dt": 8.0, "usage": {...},
      "thinking": "..."              // up to 3000 chars of <think>...</think>
    },
    ...
  ],
  "final_output": "shopify.duckdb",  // or null if terminate was never called
  "result_path": "/path/.../shopify.duckdb"
}
```

`ephemeral_attempts` is non-null on steps that needed retries — useful for
diagnosing failure modes.

## How to verify the score

```bash
cd ..                       # to v19_publication/
bash fetch_spider2.sh       # needed once, fetches the upstream gold answers
bash eval.sh results
tail -1 results/eval.log
# expected: 0.19117647058823528 13 68
```

If the verification produces a different number, the upstream
`spider2_data/evaluation_suite/gold/` may have changed since this run was
scored — pin `SPIDER2_COMMIT` in `fetch_spider2.sh` and refetch.
