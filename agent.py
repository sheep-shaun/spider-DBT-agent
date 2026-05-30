#!/usr/bin/env python3
"""
Spider 2.0-DBT agent for open-weight LLMs served via llama-cpp-python.

The agent is a single-file ReAct-style loop that drives a quantized GGUF model
through the Spider 2.0-DBT tasks (https://spider2-sql.github.io). It exposes
five tools — bash, local_db_sql, create_file, edit_file, terminate — and
collects each tool's raw output through a per-call summarizer to keep the
context window small. Three context-management mechanisms keep the agent from
drowning in repeated reads of the same file:

  * AUTO-RAW.   A second identical tool call skips the summarizer and inserts
                the raw observation, so exact strings (column names, errors,
                etc.) survive verbatim when the summary lost them.

  * RAW-TTL.    A raw block is replaced with a short placeholder once
                RAW_TTL_STEPS steps have elapsed, capping its context cost.

  * REPEAT-REJECT (soft). A third identical call is rejected for the current
                step; after MAX_ATTEMPTS_PER_STEP rejects the step is skipped
                with a synthetic "do something different" message in history.
                Importantly, when a raw block expires (above) the repeat
                counter for that signature is decremented — so an expired
                call can be re-issued to refresh stale info.

The runner depends on the upstream Spider 2.0 repository for:
  * spider-agent-dbt action defs (unused at runtime; we keep the import only
    so the path is resolvable for downstream tools — see SPIDER_AGENT_DBT).
  * spider2-dbt/examples/         — per-task workspace templates
  * spider2-dbt/examples/spider2-dbt.jsonl — task instructions
"""
import argparse
import csv
import json
import os
import random
import re
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

from llama_cpp import Llama
from transformers import AutoTokenizer


# --------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent
SPIDER2 = ROOT / "spider2_data"
DBT_EXAMPLES = SPIDER2 / "examples"
DBT_JSONL = DBT_EXAMPLES / "spider2-dbt.jsonl"

# Truncate raw tool observations before they are seen by the summarizer or
# (when raw-bypass kicks in) inserted into history.
MAX_OBS_LENGTH = 40_000

# Number of attempts the runner makes within a single step before it gives up
# on producing an accepted tool call (NO_TOOL_CALL / no-terminate / repeated).
MAX_ATTEMPTS_PER_STEP = 3

# How many steps a raw observation block stays in the visible history before
# it is replaced with a short placeholder. The repeat-call counter for that
# signature is also decremented at that point.
RAW_TTL_STEPS = 3

# Memory window. We retain at most this many Results messages in the agent's
# visible history (older ones are dropped).
MAX_MEMORY_LENGTH = 15


# --------------------------------------------------------------------------------
# Model loading + inference
# --------------------------------------------------------------------------------

def load_model(gguf_path: str, tokenizer_repo: str, n_ctx: int, n_gpu_layers: int):
    print(f"Loading tokenizer from HF: {tokenizer_repo} ...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_repo, trust_remote_code=True)
    print(f"Loading GGUF: {gguf_path} (n_ctx={n_ctx}, n_gpu_layers={n_gpu_layers}) ...", flush=True)
    t0 = time.time()
    llm = Llama(
        model_path=gguf_path,
        n_ctx=n_ctx,
        n_gpu_layers=n_gpu_layers,
        n_batch=512,
        n_threads=4,
        verbose=False,
        logits_all=False,
        seed=0,
    )
    print(f"Model loaded in {time.time() - t0:.1f}s", flush=True)
    return tokenizer, llm


def call_model(tokenizer, llm, messages, max_new_tokens=2500, tools=None):
    """Apply the HF chat template (enable_thinking=True) then run llama-cpp completion.

    Returns (visible_text, thinking_text, usage, dt)."""
    kwargs = dict(tokenize=False, add_generation_prompt=True, enable_thinking=True)
    if tools is not None:
        kwargs["tools"] = tools
    try:
        prompt = tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        # Tokenizers that don't accept `enable_thinking` (non-Qwen3 family).
        kwargs.pop("enable_thinking", None)
        prompt = tokenizer.apply_chat_template(messages, **kwargs)

    input_ids = llm.tokenize(prompt.encode("utf-8"))
    input_len = len(input_ids)

    t0 = time.time()
    out = llm.create_completion(
        prompt=prompt,
        max_tokens=max_new_tokens,
        temperature=0.0,
        top_p=1.0,
        top_k=1,
        repeat_penalty=1.0,
        stream=False,
    )
    dt = time.time() - t0

    text = out["choices"][0]["text"]
    usage_raw = out.get("usage", {}) or {}
    output_len = usage_raw.get("completion_tokens") or len(
        llm.tokenize(text.encode("utf-8"), add_bos=False)
    )

    thinking_text = ""
    visible_text = text
    if "<think>" in text:
        m = re.match(r"\s*<think>(.*?)</think>(.*)", text, flags=re.DOTALL)
        if m:
            thinking_text = m.group(1).strip()
            visible_text = m.group(2).strip()
        else:
            thinking_text = text.split("<think>", 1)[1].strip()
            visible_text = ""

    usage = {
        "prompt_tokens": input_len,
        "completion_tokens": output_len,
        "total_tokens": input_len + output_len,
        "tokens_per_sec": output_len / dt if dt > 0 else 0,
        "thinking_chars": len(thinking_text),
    }
    return visible_text, thinking_text, usage, dt


# --------------------------------------------------------------------------------
# Tool executors (run inside the task workspace)
# --------------------------------------------------------------------------------

def _truncate(text: str) -> str:
    if len(text) > MAX_OBS_LENGTH:
        return text[:MAX_OBS_LENGTH] + "\n[Observation too long, truncated]"
    return text


def exec_bash(workspace: Path, code: str) -> str:
    try:
        env = os.environ.copy()
        local_bin = str(Path.home() / ".local" / "bin")
        env["PATH"] = local_bin + os.pathsep + env.get("PATH", "")
        result = subprocess.run(
            code, shell=True, cwd=str(workspace),
            capture_output=True, text=True, timeout=300, env=env,
        )
        out = result.stdout + ("\n" + result.stderr if result.stderr else "")
        return out.strip() or "Command executed successfully. No output."
    except subprocess.TimeoutExpired:
        return "Error: command timed out (300s)"
    except Exception as e:
        return f"Error: {e}"


def exec_sql_duckdb(workspace: Path, file_path: str, command: str, output: str) -> str:
    import duckdb
    db_path = (workspace / file_path).resolve()
    if not db_path.exists():
        return f"Error: database file {file_path} not found in workspace."
    try:
        conn = duckdb.connect(str(db_path), read_only=False)
        result = conn.execute(command)
        rows = result.fetchall()
        cols = [d[0] for d in result.description] if result.description else []
        conn.close()
    except Exception as e:
        return f"SQL Error: {e}"
    if output and output not in ("direct", "directly", "", "None"):
        out_path = workspace / output
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", newline="") as f:
            w = csv.writer(f)
            if cols:
                w.writerow(cols)
            w.writerows(rows)
        head = "\n".join(",".join(map(str, r)) for r in rows[:5])
        return (f"SQL executed. Rows: {len(rows)}. Saved to {output}.\n"
                f"Columns: {cols}\nFirst rows:\n{head}")
    head = [cols] + list(rows[:50])
    pretty = "\n".join(",".join(map(str, r)) for r in head)
    return f"SQL executed. Rows: {len(rows)}.\n{pretty}"


def exec_sql(workspace: Path, file_path: str, command: str, output: str) -> str:
    if file_path.endswith(".duckdb") or file_path.endswith(".db"):
        return exec_sql_duckdb(workspace, file_path, command, output)
    db_path = (workspace / file_path).resolve()
    if not db_path.exists():
        return f"Error: database file {file_path} not found in workspace."
    try:
        conn = sqlite3.connect(str(db_path))
        cur = conn.cursor()
        cur.execute(command)
        rows = cur.fetchall()
        cols = [d[0] for d in cur.description] if cur.description else []
        conn.close()
    except Exception as e:
        return f"SQL Error: {e}"
    if output and output not in ("direct", "directly", "", "None"):
        out_path = workspace / output
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", newline="") as f:
            w = csv.writer(f)
            if cols:
                w.writerow(cols)
            w.writerows(rows)
        head = "\n".join(",".join(map(str, r)) for r in rows[:5])
        return (f"SQL executed. Rows: {len(rows)}. Saved to {output}.\n"
                f"Columns: {cols}\nFirst rows:\n{head}")
    head = [cols] + list(rows[:50])
    pretty = "\n".join(",".join(map(str, r)) for r in head)
    return f"SQL executed. Rows: {len(rows)}.\n{pretty}"


def create_file_op(workspace: Path, filepath: str, content: str) -> str:
    p = workspace / filepath
    if p.exists():
        return f"Error: file {filepath} already exists. Use edit_file to overwrite."
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content)
    return f"File {filepath} created ({len(content)} bytes)."


def edit_file_op(workspace: Path, filepath: str, content: str) -> str:
    p = workspace / filepath
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content)
    return f"File {filepath} written."


def setup_workspace(example, workspaces_root: Path) -> Path:
    """Copy the per-task workspace template into workspaces_root/<iid>/."""
    iid = example["instance_id"]
    ws = workspaces_root / iid
    if ws.exists():
        shutil.rmtree(ws)
    src = DBT_EXAMPLES / iid
    assert src.exists(), f"missing example dir: {src}"
    shutil.copytree(src, ws)
    return ws


# --------------------------------------------------------------------------------
# Tool schemas (Qwen native tool_call XML)
# --------------------------------------------------------------------------------

_RAW_FLAG_DESC = (
    "If true, skip summarization and put the raw observation text directly "
    "into the history (use sparingly when exact strings matter: schema names, "
    "column lists, error messages). If false or omitted, the result is summarized."
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": (
                "Execute a shell command in the working directory. Use for `cat`, "
                "`ls`, `find`, `grep`, `dbt run`, etc. Non-interactive only."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Shell command. Example: \"ls -la\" or \"dbt run --select my_model\"."},
                    "purpose": {"type": "string", "description": "Why you are calling this tool — what you expect to learn or accomplish. Used to give a summarizer agent useful context."},
                    "raw": {"type": "boolean", "description": _RAW_FLAG_DESC},
                },
                "required": ["code", "purpose"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "local_db_sql",
            "description": "Execute a SQL command on a local SQLite or DuckDB file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string", "description": "Relative path to the DB file, e.g. \"jira.duckdb\"."},
                    "command": {"type": "string", "description": "SQL command, e.g. \"SELECT name FROM sqlite_master WHERE type='table'\"."},
                    "output": {"type": "string", "description": "\"direct\" to print results, or a CSV path to save."},
                    "purpose": {"type": "string", "description": "Why you are calling this tool — what you expect to learn. Used to give a summarizer agent useful context."},
                    "raw": {"type": "boolean", "description": _RAW_FLAG_DESC},
                },
                "required": ["file_path", "command", "output", "purpose"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_file",
            "description": "Create a NEW file. Fails if the file already exists (use edit_file for existing files).",
            "parameters": {
                "type": "object",
                "properties": {
                    "filepath": {"type": "string", "description": "Relative path, e.g. \"models/foo.sql\"."},
                    "content": {"type": "string", "description": "Full file contents."},
                },
                "required": ["filepath", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Overwrite an existing file with new content (or create it if absent).",
            "parameters": {
                "type": "object",
                "properties": {
                    "filepath": {"type": "string", "description": "Relative path."},
                    "content": {"type": "string", "description": "Full new content."},
                },
                "required": ["filepath", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "terminate",
            "description": (
                "End the task and submit the result file. For DBT tasks the answer is "
                "usually the .duckdb file in the working directory (after you wrote/ran "
                "your dbt models)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "output": {"type": "string", "description": "Filename of the result, e.g. \"jira.duckdb\" or \"result.csv\"."},
                },
                "required": ["output"],
            },
        },
    },
]


SAVE_INFO_TOOL = [{
    "type": "function",
    "function": {
        "name": "save_information",
        "description": "Save a concise note that will be visible to the downstream agent.",
        "parameters": {
            "type": "object",
            "properties": {
                "info": {"type": "string", "description": "Concise summary."},
            },
            "required": ["info"],
        },
    },
}]


# --------------------------------------------------------------------------------
# Tool-call parsing (Qwen native XML)
# --------------------------------------------------------------------------------

TOOL_CALL_RE = re.compile(
    r"<tool_call>\s*<function=([^>]+)>\s*(.*?)\s*</function>\s*</tool_call>",
    re.DOTALL,
)
PARAM_RE = re.compile(
    r"<parameter=([^>]+)>\s*(.*?)\s*</parameter>",
    re.DOTALL,
)
# Fallback for malformed emissions like <function=NAME>info="VALUE"</function>
# (Qwen sometimes drops the opening <parameter=KEY> tag on single-arg tools).
PARAM_KV_RE = re.compile(
    r'(\w+)\s*=\s*"((?:[^"\\]|\\.)*)"',
    re.DOTALL,
)


def parse_tool_calls(text: str):
    """Extract list of {'name': str, 'arguments': dict} from model text."""
    calls = []
    for m in TOOL_CALL_RE.finditer(text):
        name = m.group(1).strip()
        body = m.group(2)
        args = {}
        for pm in PARAM_RE.finditer(body):
            args[pm.group(1).strip()] = pm.group(2)
        if not args:
            for pm in PARAM_KV_RE.finditer(body):
                args[pm.group(1)] = pm.group(2)
        calls.append({"name": name, "arguments": args})
    return calls


def strip_tool_call_blocks(text: str) -> str:
    return TOOL_CALL_RE.sub("", text).strip()


def execute_one_tool_call(workspace, tc):
    """Returns (observation, is_terminate, terminate_output)."""
    name = tc["name"]
    args = tc.get("arguments", {})
    if name == "bash":
        code = args.get("code", "")
        if not code:
            return "Error: bash requires `code` parameter.", False, None
        return exec_bash(workspace, code), False, None
    if name == "local_db_sql":
        fp = args.get("file_path", "")
        cmd = args.get("command", "")
        out = args.get("output", "direct")
        if not fp or not cmd:
            return "Error: local_db_sql requires file_path and command.", False, None
        return exec_sql(workspace, fp, cmd, out), False, None
    if name == "create_file":
        fp = args.get("filepath", "")
        content = args.get("content", "")
        if not fp:
            return "Error: create_file requires filepath.", False, None
        return create_file_op(workspace, fp, content), False, None
    if name == "edit_file":
        fp = args.get("filepath", "")
        content = args.get("content", "")
        if not fp:
            return "Error: edit_file requires filepath.", False, None
        return edit_file_op(workspace, fp, content), False, None
    if name == "terminate":
        out = args.get("output", "")
        return f"Terminate(output={out!r})", True, out
    return f"Unknown tool: {name}", False, None


# --------------------------------------------------------------------------------
# Per-tool summarizer (compaction sub-call)
# --------------------------------------------------------------------------------

SUMMARIZER_SYSTEM = """You are the agent's memory: you read a tool result and write a concise note for the agent to remember.

The agent's task:
<task>
{task}
</task>

You will be shown:
1. The agent's full conversation history so far (its system prompt, prior tool calls, prior summaries, and the most recent assistant turn).
2. ONE specific tool call the agent made, along with the `purpose` the agent stated for that call.
3. The raw result of that tool call.

Your job: write a concise note about what the agent LEARNED from THIS specific tool result, taking the conversation context into account. Be specific (schemas, columns, errors, file/model paths, key values). Skip verbose raw output. Watch for:
- **Redundancy**: if this result confirms what the agent already knew, say so explicitly — "(redundant — same info as step X)" — so the agent doesn't loop.
- **Gaps**: if the result reveals that something the task requires is missing (e.g. a model defined in yml but no .sql file), flag it — "GAP: missing models/X.sql".

Call `save_information(info="...")` with one concise string, OR reply with plain text — both are accepted."""


def summarize_tool_result(tokenizer, llm, task_instruction, tc, raw_obs,
                          prior_history,
                          max_new_tokens=600, max_obs_chars=8000):
    args = tc.get("arguments", {})
    purpose = args.get("purpose", "").strip() or "(no purpose stated)"
    visible_args = {k: v for k, v in args.items() if k != "purpose"}
    args_repr = ", ".join(f"{k}={(v if len(v) <= 200 else v[:200] + '...')!r}"
                          for k, v in visible_args.items())
    call_repr = f"{tc['name']}({args_repr})"

    obs_for_summarizer = raw_obs
    if len(obs_for_summarizer) > max_obs_chars:
        obs_for_summarizer = (obs_for_summarizer[:max_obs_chars]
                              + f"\n[...obs truncated, original was {len(raw_obs)} chars...]")

    msgs = [{"role": "system", "content": SUMMARIZER_SYSTEM.format(task=task_instruction)}]
    for m in prior_history:
        if m.get("role") == "system":
            continue
        msgs.append(m)
    user_ask = (
        f"The agent has just executed one tool call (it may have emitted others in the same turn; "
        f"you're only looking at THIS specific one).\n\n"
        f"Tool call: `{call_repr}`\n"
        f"Stated purpose: {purpose!r}\n\n"
        f"Raw result of this call:\n```\n{obs_for_summarizer}\n```\n\n"
        f"Write a concise note about what the agent LEARNED from this specific result, "
        f"in the context of the conversation above. Flag redundancy or gaps if relevant."
    )
    msgs.append({"role": "user", "content": user_ask})

    text, _, usage, dt = call_model(
        tokenizer, llm, msgs,
        max_new_tokens=max_new_tokens,
        tools=SAVE_INFO_TOOL,
    )
    tcs = parse_tool_calls(text)
    for sub_tc in tcs:
        if sub_tc["name"] == "save_information":
            info = sub_tc.get("arguments", {}).get("info", "").strip()
            if info:
                return info, usage, dt
    fallback = strip_tool_call_blocks(text).strip()
    return (fallback or "[empty summary]"), usage, dt


# --------------------------------------------------------------------------------
# System prompt + ephemeral step reminder
# --------------------------------------------------------------------------------

NATIVE_DBT_SYSTEM = """{ephemeral_intro}You need to complete a given task in a DBT project.
You are starting in the working directory. All paths in your tool calls should be relative to it.
You can call the tools listed above. Each tool call must use the `<tool_call><function=...>...</function></tool_call>` XML format.
You may emit multiple tool calls in one assistant turn; they execute in the order you list them. State changes from earlier calls in the same turn are visible to later calls.
For each step, you must emit at least one tool call. The maximum number of steps you can take is {max_steps}.

# DBT Project Hint #
1. **For dbt projects**, first read the dbt project files. Your task is to write SQL queries to handle the data transformation and solve the task.
2. All necessary data is stored in the **DuckDB**. You can use local_db_sql to explore the database. do **not** use the DuckDB CLI.
3. **Solve the task** by reviewing the YAML files, understanding the task requirements, understanding the database and identifying the SQL transformations needed to complete the project.
4. The project is an unfinished project. You need to understand the task and refer to the YAML file to identify which defined model SQLs are incomplete. You must complete these SQLs in order to finish the project.
5. When encountering bugs, you must not attempt to modify the yml file; instead, you should write correct SQL based on the existing yml.
6. After writing all required SQL, run `dbt run` to update the database.
7. You may need to write multiple SQL queries to get the correct answer; do not easily assume the task is complete. You must complete all SQL queries according to the YAML files.
8. You'd better to verify the new data models generated in the database to ensure they meet the definitions in the YAML files.
9. In most cases, you do not need to modify existing SQL files; you only need to create new SQL files according to the YAML files. You should only make modifications if the SQL file clearly appears to be unfinished at the end.
10. Once the data transformation is complete and the task is solved, call `terminate` with the DuckDB filename. DO NOT terminate with a CSV file for dbt tasks.

# REPEAT-CALL POLICY #
Identical tool calls (same name and same arguments, ignoring `purpose`) are tracked across this task:
  • 1st call: result is summarized into a short note.
  • 2nd identical call: the SUMMARIZER IS SKIPPED — you get the RAW result text (use this if you need exact strings: schema, column names, error messages).
  • 3rd identical call: the whole step is REJECTED and you must retry. Re-calling the same thing doesn't yield new information.
If you need the same info but in a different shape, change the command (e.g. `head -20` instead of `cat`, or a different SELECT). When you've explored enough, write models with create_file and call terminate.

# RAW BLOCK EXPIRY #
Raw observation blocks are tagged `[raw, step N] ... [/raw]` in the conversation. They EXPIRE {raw_ttl_steps} steps after they were added — at that point the text is replaced with a short placeholder like `[raw from step N — expired (X chars dropped)]`. This keeps the context lean. When a raw block expires, the corresponding call also frees a slot in the repeat-call counter — so you CAN safely re-issue the same call to get a fresh raw result after the TTL window.

# TASK #
{task}"""


def build_ephemeral_reminder(step_idx: int, max_steps: int) -> str:
    """Step reminder rendered fresh each step. Not saved to history."""
    remaining = max_steps - step_idx
    if remaining == 1:
        return (
            "<reminder>\n"
            f"**THIS IS YOUR LAST STEP (step {step_idx+1} of {max_steps}).** "
            "You MUST include a `terminate` tool call in this turn — other tool calls may precede it (e.g. a final `dbt run`), "
            "but if `terminate` is missing the turn will be rejected and you will be asked to retry.\n"
            "For DBT tasks, `terminate(output=\"<dataset>.duckdb\")` is usually correct.\n"
            "</reminder>"
        )
    if 2 <= remaining <= 4:
        work_left = remaining - 1
        plural = "step" if work_left == 1 else "steps"
        return (
            "<reminder>\n"
            f"**WIND-DOWN: you have {work_left} working {plural} left "
            f"(this is step {step_idx+1} of {max_steps}; the final step REQUIRES a `terminate` tool call).** "
            "Finalize NOW: if your dbt models aren't written and run yet, do it in these remaining working steps. "
            "Remember you can emit multiple tool calls in one turn.\n"
            "</reminder>"
        )
    return (
        "<reminder>\n"
        f"Steps remaining: {remaining} (this is step {step_idx+1} of {max_steps}). "
        "Tip: you can emit multiple tool calls in one turn — they execute in order. "
        "Don't over-explore: probe the schema briefly, then write models and call dbt run.\n"
        "</reminder>"
    )


def build_system_message(instruction: str, max_steps: int, step_idx: int) -> str:
    ephemeral_intro = build_ephemeral_reminder(step_idx, max_steps) + "\n\n"
    return NATIVE_DBT_SYSTEM.format(
        ephemeral_intro=ephemeral_intro, task=instruction, max_steps=max_steps,
        raw_ttl_steps=RAW_TTL_STEPS,
    )


def make_error_no_tools() -> str:
    return (
        "Your previous response did not contain any valid <tool_call> block. "
        "You MUST call at least one tool. Use the XML format:\n"
        "<tool_call>\n<function=NAME>\n<parameter=KEY>\nvalue\n</parameter>\n</function>\n</tool_call>\n"
        "Try again."
    )


def make_error_no_terminate(tool_names) -> str:
    listed = ", ".join(tool_names) if tool_names else "(none)"
    return (
        f"This is the LAST step but your response did not include the `terminate` tool. "
        f"Your tool calls were: {listed}. "
        "You MUST include `terminate(output=\"<filename>\")` in this turn. "
        "Other tool calls may come first (e.g. a final `dbt run`) but terminate must be present. "
        "Try again."
    )


# --------------------------------------------------------------------------------
# Repeat-call tracking + raw-block expiry
# --------------------------------------------------------------------------------

def arg_signature(name: str, args: dict) -> tuple:
    """Stable signature for repeat detection, ignoring `purpose` / `raw`."""
    filtered = {k: v for k, v in args.items() if k not in ("purpose", "raw")}
    try:
        return (name, json.dumps(filtered, sort_keys=True, default=str))
    except Exception:
        return (name, repr(sorted(filtered.items())))


RAW_BLOCK_RE = re.compile(r"\[raw, step (\d+)\]\n(.*?)\n\[/raw\]", re.DOTALL)


def expire_old_raw_in_history(history_msgs, current_step_idx, ttl_steps=RAW_TTL_STEPS):
    """Replace raw blocks older than ttl_steps with a short placeholder."""
    out = []
    for m in history_msgs:
        c = m.get("content", "")
        if "[raw, step " not in c:
            out.append(m)
            continue
        def replacer(match):
            step_num = int(match.group(1))
            inner = match.group(2)
            age = (current_step_idx + 1) - step_num
            if age > ttl_steps:
                return (f"[raw from step {step_num} — expired ({len(inner)} chars "
                        f"dropped from context after {ttl_steps} steps)]")
            return match.group(0)
        out.append({"role": m["role"],
                    "content": RAW_BLOCK_RE.sub(replacer, c)})
    return out


# --------------------------------------------------------------------------------
# Main agent loop (one task)
# --------------------------------------------------------------------------------

def run_agent(example, workspaces_root, tokenizer, llm, n_ctx,
              max_steps=40, max_new_tokens=2500):
    iid = example["instance_id"]
    print(f"\n=== {iid} ===", flush=True)
    print(f"Q: {example['instruction'][:200]}", flush=True)

    ws = setup_workspace(example, workspaces_root)
    initial_obs_content = (f"You are in the working directory. "
                           f"Files: {sorted(os.listdir(ws))}")

    history = []
    totals = {
        "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
        "api_calls": 0, "wall_time": 0.0, "gen_time": 0.0,
        "thinking_total_chars": 0,
    }
    trace = []
    final_terminate_output = None
    t_example_start = time.time()
    peak_prompt_tokens = 0
    sig_history = {}  # sig -> list of (step_idx, was_raw)

    def active_sig_count(sig, current_step_idx):
        """Count calls still 'active' at current step: summarized (info kept forever)
        plus raw calls whose raw block has not yet expired."""
        n = 0
        for s_idx, was_raw in sig_history.get(sig, []):
            if not was_raw:
                n += 1
            else:
                age = current_step_idx - s_idx
                if age < RAW_TTL_STEPS:
                    n += 1
        return n

    for step in range(max_steps):
        if len(history) > MAX_MEMORY_LENGTH * 2:
            history = history[-(MAX_MEMORY_LENGTH * 2):]
        is_last_step = (step == max_steps - 1)

        system_msg = build_system_message(example["instruction"], max_steps, step)
        reminder_text = build_ephemeral_reminder(step, max_steps)
        effective_history = expire_old_raw_in_history(history, step, ttl_steps=RAW_TTL_STEPS)

        if step == 0:
            base_msgs = [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": initial_obs_content + "\n\n" + reminder_text},
            ]
        else:
            base_msgs = (
                [{"role": "system", "content": system_msg},
                 {"role": "user", "content": initial_obs_content}]
                + effective_history
                + [{"role": "user", "content": reminder_text}]
            )

        # ---- inner retry loop ------------------------------------------------
        ephemeral_attempts = []
        accepted_tool_calls = None
        accepted_text = ""
        accepted_thinking = ""
        step_total_usage = {"prompt_tokens": 0, "completion_tokens": 0,
                            "total_tokens": 0, "thinking_chars": 0}
        step_total_dt = 0.0

        for attempt in range(MAX_ATTEMPTS_PER_STEP):
            msgs = list(base_msgs)
            for ea in ephemeral_attempts:
                msgs.append({"role": "assistant", "content": ea["text"]})
                err_content = ea["error_msg"] + "\n\n" + reminder_text
                msgs.append({"role": "user", "content": err_content})

            # On the final step, expose only `terminate` to the model — this
            # neutralizes the Qwen template's built-in "If there is no function
            # call available, answer like normal" instruction.
            tools_for_call = (
                [t for t in TOOLS if t["function"]["name"] == "terminate"]
                if is_last_step else TOOLS
            )
            text, thinking_text, usage, dt = call_model(
                tokenizer, llm, msgs,
                max_new_tokens=max_new_tokens,
                tools=tools_for_call,
            )
            for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
                step_total_usage[k] += usage[k]
            step_total_usage["thinking_chars"] += usage.get("thinking_chars", 0)
            step_total_dt += dt
            totals["api_calls"] += 1
            peak_prompt_tokens = max(peak_prompt_tokens, usage["prompt_tokens"])

            tool_calls = parse_tool_calls(text)
            if not tool_calls:
                print(f"  step {step+1}.{attempt+1}: NO TOOL_CALL (text_len={len(text)}); "
                      f"{'retry' if attempt < MAX_ATTEMPTS_PER_STEP - 1 else 'FAIL'}", flush=True)
                ephemeral_attempts.append({"text": text, "error_kind": "no_tools",
                                           "error_msg": make_error_no_tools()})
                continue

            if is_last_step and not any(tc["name"] == "terminate" for tc in tool_calls):
                names = [tc["name"] for tc in tool_calls]
                print(f"  step {step+1}.{attempt+1}: no terminate on LAST step ({names}); "
                      f"{'retry' if attempt < MAX_ATTEMPTS_PER_STEP - 1 else 'FAIL'}",
                      flush=True)
                ephemeral_attempts.append({"text": text, "error_kind": "no_terminate_last",
                                           "error_msg": make_error_no_terminate(names)})
                continue

            # Repeat-call check: would any tool call be the 3rd+ identical?
            step_count = {}
            over = {}  # sig -> (call_repr, total_after)
            for tc in tool_calls:
                if tc["name"] == "terminate":
                    continue
                sig = arg_signature(tc["name"], tc.get("arguments", {}))
                step_count[sig] = step_count.get(sig, 0) + 1
                total_after = active_sig_count(sig, step) + step_count[sig]
                if total_after >= 3 and sig not in over:
                    args = tc.get("arguments", {})
                    visible = {k: v for k, v in args.items() if k not in ("purpose", "raw")}
                    args_repr = ", ".join(f"{k}={v!r}" for k, v in visible.items())
                    over[sig] = (f"{tc['name']}({args_repr})", total_after)
            if over:
                err_lines = [
                    "This step is rejected because some of your tool calls "
                    "are the 3rd (or later) identical call with the same "
                    "arguments. Repeating the same call doesn't yield new "
                    "information — the result is identical to before, and "
                    "you already got the raw output on the 2nd call. "
                    "Try a different action (read a different file, write a "
                    "model, or terminate)."
                ]
                for call_repr, total in over.values():
                    err_lines.append(f"  • would-be-call-#{total}: {call_repr}")
                print(f"  step {step+1}.{attempt+1}: repeated tool call(s) "
                      f"({[v[0][:60] for v in over.values()]}); "
                      f"{'retry' if attempt < MAX_ATTEMPTS_PER_STEP - 1 else 'FAIL'}",
                      flush=True)
                ephemeral_attempts.append({"text": text, "error_kind": "repeated_call",
                                           "error_msg": "\n".join(err_lines)})
                continue

            # success
            accepted_tool_calls = tool_calls
            accepted_text = text
            accepted_thinking = thinking_text
            break

        for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
            totals[k] += step_total_usage[k]
        totals["thinking_total_chars"] += step_total_usage["thinking_chars"]
        totals["gen_time"] += step_total_dt

        ctx_pct = 100.0 * peak_prompt_tokens / max(n_ctx, 1)
        print(f"  [ctx]: prompt_tokens={step_total_usage['prompt_tokens']} "
              f"(peak this run = {peak_prompt_tokens} / {n_ctx} = {ctx_pct:.1f}%)",
              flush=True)

        # ---- handle a fully-failed step (all 3 retries rejected) ------------
        if accepted_tool_calls is None:
            all_repeated = (ephemeral_attempts
                            and all(ea["error_kind"] == "repeated_call"
                                    for ea in ephemeral_attempts))
            if all_repeated:
                # Soft pass: keep the task running with a synthetic Results msg.
                synthetic = (
                    "Results:\n"
                    "- (no tool calls executed at this step. All 3 of your attempts proposed "
                    "tool calls that had already been made 2 or more times with the same "
                    "arguments — the repeat-call policy blocked them. Re-reading the same "
                    "files will not give you new information. For your next step, do "
                    "something DIFFERENT: write a model with create_file, fix one with "
                    "edit_file, run dbt, query with local_db_sql, or call terminate.)"
                )
                print(f"  step {step+1}: all {MAX_ATTEMPTS_PER_STEP} attempts were repeated-call "
                      f"rejects; soft-pass (no tools run), continuing to next step",
                      flush=True)
                history.append({"role": "user", "content": synthetic})
                trace.append({
                    "step": step + 1, "tool_calls": [], "executed": 0,
                    "raw_responses": [], "summaries": [],
                    "n_attempts": len(ephemeral_attempts),
                    "ephemeral_attempts": [{"text": ea["text"][:300],
                                            "error_kind": ea["error_kind"]}
                                           for ea in ephemeral_attempts],
                    "soft_pass_repeated": True,
                    "dt": step_total_dt, "usage": step_total_usage,
                    "thinking": (accepted_thinking or "")[:3000],
                })
                continue
            # Hard abort otherwise (NO_TOOL_CALL / no-terminate on last step).
            print(f"  step {step+1}: all {MAX_ATTEMPTS_PER_STEP} attempts failed; aborting task",
                  flush=True)
            trace.append({
                "step": step + 1, "tool_calls": [], "responses": [],
                "ephemeral_attempts": [{"text": ea["text"][:300],
                                        "error_kind": ea["error_kind"]}
                                       for ea in ephemeral_attempts],
                "retries_exhausted": True,
                "dt": step_total_dt, "usage": step_total_usage,
                "thinking": (accepted_thinking or "")[:3000],
            })
            break

        # ---- execute accepted tool calls in order ---------------------------
        tool_raw_responses = []
        tool_summaries = []
        done = False
        for tc_idx, tc in enumerate(accepted_tool_calls):
            obs_resp, is_term, term_out = execute_one_tool_call(ws, tc)
            obs_resp = _truncate(obs_resp)
            tool_raw_responses.append(obs_resp)

            short_args = {k: (v[:80] + "...") if isinstance(v, str) and len(v) > 80 else v
                          for k, v in tc.get("arguments", {}).items()}
            print(f"    call {tc_idx+1}/{len(accepted_tool_calls)}: "
                  f"{tc['name']}({short_args})", flush=True)

            if is_term:
                tool_summaries.append(obs_resp)
                final_terminate_output = term_out
                done = True
                break

            # Decide raw vs summarize.
            args = tc.get("arguments", {})
            raw_arg = args.get("raw")
            raw_explicit = (raw_arg is True
                            or (isinstance(raw_arg, str) and raw_arg.strip().lower() == "true"))
            sig = arg_signature(tc["name"], args)
            raw_auto = False
            if not raw_explicit:
                if active_sig_count(sig, step) >= 1:
                    raw_auto = True
            raw_flag = raw_explicit or raw_auto

            sig_history.setdefault(sig, []).append((step, raw_flag))

            if raw_flag:
                tool_summaries.append(obs_resp)
                reason = "raw=true" if raw_explicit else "auto-raw"
                print(f"      └─ raw bypass ({reason}): {len(obs_resp)} chars of raw obs",
                      flush=True)
                continue

            # Summarize.
            summary, sum_usage, sum_dt = summarize_tool_result(
                tokenizer, llm, example["instruction"], tc, obs_resp,
                prior_history=list(base_msgs),
            )
            tool_summaries.append(summary)
            totals["api_calls"] += 1
            for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
                totals[k] += sum_usage[k]
            totals["thinking_total_chars"] += sum_usage.get("thinking_chars", 0)
            totals["gen_time"] += sum_dt
            step_total_dt += sum_dt
            peak_prompt_tokens = max(peak_prompt_tokens, sum_usage["prompt_tokens"])
            print(f"      └─ summary ({sum_dt:.1f}s, +{sum_usage['completion_tokens']}tok): "
                  f"{(summary[:140] + '...') if len(summary) > 140 else summary}",
                  flush=True)

        retry_marker = f" [{len(ephemeral_attempts)+1} attempts]" if ephemeral_attempts else ""
        print(f"  step {step+1} ({step_total_dt:.1f}s, "
              f"+{step_total_usage['completion_tokens']}tok main + summarizer subcalls"
              f"{retry_marker}): {len(accepted_tool_calls)} tool_call(s); "
              f"executed {len(tool_raw_responses)}", flush=True)

        # ---- record into history --------------------------------------------
        executed_count = len(tool_raw_responses)
        result_lines = ["Results:"]
        for tc, summary in zip(accepted_tool_calls[:executed_count], tool_summaries):
            args = tc.get("arguments", {})
            visible = {k: v for k, v in args.items() if k not in ("purpose", "raw")}
            args_short_parts = []
            for k, v in visible.items():
                if isinstance(v, str):
                    args_short_parts.append(f"{k}={(v if len(v) <= 80 else v[:80] + '...')!r}")
                else:
                    args_short_parts.append(f"{k}={v!r}")
            args_short = ", ".join(args_short_parts)
            purpose = str(args.get("purpose", "")).strip()
            prefix = f"- {tc['name']}({args_short})"

            raw_arg = args.get("raw")
            was_raw_explicit = (raw_arg is True
                                or (isinstance(raw_arg, str) and raw_arg.strip().lower() == "true"))
            sig = arg_signature(tc["name"], args)
            # active_sig_count was already incremented for this step; figure out
            # whether this specific entry was raw by querying sig_history.
            entries = sig_history.get(sig, [])
            entry_step = step
            was_raw = was_raw_explicit
            for s_idx, raw_flag_entry in entries:
                if s_idx == entry_step:
                    was_raw = was_raw or raw_flag_entry
            if was_raw_explicit:
                prefix += "  [raw=true]"
            elif was_raw:
                prefix += "  [raw=auto]"
            if purpose:
                purpose_short = (purpose[:120] + "...") if len(purpose) > 120 else purpose
                prefix += f"  [purpose: {purpose_short!r}]"

            if was_raw:
                result_lines.append(f"{prefix}\n  → [raw, step {step+1}]\n{summary}\n[/raw]")
            else:
                result_lines.append(f"{prefix}\n  → {summary}")
        history.append({"role": "user", "content": "\n".join(result_lines)})

        trace.append({
            "step": step + 1,
            "tool_calls": [{"name": tc["name"],
                            "args_short": {k: (v[:200] if isinstance(v, str) else v)
                                           for k, v in tc.get("arguments", {}).items()}}
                           for tc in accepted_tool_calls],
            "executed": executed_count,
            "raw_responses": [r[:500] for r in tool_raw_responses],
            "summaries": [s[:500] for s in tool_summaries],
            "n_attempts": len(ephemeral_attempts) + 1,
            "ephemeral_attempts": [{"text": ea["text"][:300],
                                    "error_kind": ea["error_kind"]}
                                   for ea in ephemeral_attempts] if ephemeral_attempts else None,
            "dt": step_total_dt, "usage": step_total_usage,
            "thinking": (accepted_thinking or "")[:3000],
            "prompt_tokens_this_step": step_total_usage["prompt_tokens"],
        })

        if done:
            break

    totals["wall_time"] = time.time() - t_example_start
    totals["peak_prompt_tokens"] = peak_prompt_tokens

    result_path = None
    if final_terminate_output:
        cand = ws / final_terminate_output
        if cand.exists():
            result_path = cand

    print(f"  -> total: {totals['wall_time']:.1f}s wall, "
          f"{totals['api_calls']} calls, "
          f"{totals['prompt_tokens']}p/{totals['completion_tokens']}c, "
          f"peak_ctx={peak_prompt_tokens}/{n_ctx} ({100.0*peak_prompt_tokens/n_ctx:.1f}%)",
          flush=True)

    return {
        "instance_id": iid, "workspace": str(ws),
        "totals": totals, "trace": trace,
        "final_output": final_terminate_output,
        "result_path": str(result_path) if result_path else None,
    }


# --------------------------------------------------------------------------------
# CLI entry point
# --------------------------------------------------------------------------------

def load_examples():
    with open(DBT_JSONL) as f:
        return [json.loads(line) for line in f]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gguf_path", required=True,
                        help="Path to the GGUF weights file (download separately).")
    parser.add_argument("--tokenizer_repo", default="Qwen/Qwen3.6-35B-A3B",
                        help="HF repo whose chat template will be used.")
    parser.add_argument("--run_dir", default=str(ROOT / "run"),
                        help="Directory where workspaces/, traces/, submission/ and run.json go.")
    parser.add_argument("--instance_ids", default="",
                        help="Comma-separated subset of task ids. Empty = all tasks.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_steps", type=int, default=40,
                        help="Maximum agent steps per task.")
    parser.add_argument("--max_new_tokens", type=int, default=2500)
    parser.add_argument("--n_ctx", type=int, default=40960,
                        help="KV-cache window (tokens).")
    parser.add_argument("--n_gpu_layers", type=int, default=-1,
                        help="-1 = offload all layers to GPU; lower if VRAM is tight.")
    args = parser.parse_args()

    run_dir = Path(args.run_dir).expanduser()
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "workspaces").mkdir(parents=True, exist_ok=True)
    (run_dir / "submission").mkdir(parents=True, exist_ok=True)
    (run_dir / "traces").mkdir(parents=True, exist_ok=True)

    examples = load_examples()
    if args.instance_ids:
        wanted = set(args.instance_ids.split(","))
        picked = [e for e in examples if e["instance_id"] in wanted]
    else:
        picked = list(examples)
    rng = random.Random(args.seed)
    rng.shuffle(picked)
    print(f"Selected {len(picked)} DBT examples:")
    for e in picked:
        print(f"  {e['instance_id']:25s} {e['instruction'][:80]}")

    t_load_start = time.time()
    tokenizer, llm = load_model(args.gguf_path, args.tokenizer_repo,
                                args.n_ctx, args.n_gpu_layers)
    load_time = time.time() - t_load_start

    t_total_start = time.time()
    results = []
    metadata_lines = []
    for ex in picked:
        try:
            r = run_agent(
                ex, workspaces_root=run_dir / "workspaces",
                tokenizer=tokenizer, llm=llm, n_ctx=args.n_ctx,
                max_steps=args.max_steps,
                max_new_tokens=args.max_new_tokens,
            )
        except Exception as e:
            print(f"  EXCEPTION on {ex['instance_id']}: {e}", flush=True)
            import traceback
            traceback.print_exc()
            r = {"instance_id": ex["instance_id"], "error": str(e), "totals": {}, "trace": []}
        (run_dir / "traces" / f"{ex['instance_id']}.json").write_text(
            json.dumps(r, indent=2, ensure_ascii=False))

        iid = ex["instance_id"]
        sub_dir = run_dir / "submission" / iid
        sub_dir.mkdir(parents=True, exist_ok=True)
        rp = r.get("result_path")
        if rp and Path(rp).exists():
            shutil.copy(rp, sub_dir / Path(rp).name)
            metadata_lines.append({"instance_id": iid, "answer_type": "file",
                                   "answer_or_path": Path(rp).name})
        else:
            metadata_lines.append({"instance_id": iid, "answer_type": "file",
                                   "answer_or_path": "MISSING"})
        results.append(r)

    with open(run_dir / "submission" / "results_metadata.jsonl", "w") as f:
        for m in metadata_lines:
            f.write(json.dumps(m) + "\n")

    total_wall = time.time() - t_total_start
    (run_dir / "run.json").write_text(json.dumps({
        "gguf": args.gguf_path, "tokenizer": args.tokenizer_repo,
        "n": len(picked),
        "instance_ids": [e["instance_id"] for e in picked],
        "load_time_sec": load_time, "total_wall_sec": total_wall,
        "results": results,
    }, indent=2, ensure_ascii=False))

    print("\n=== USAGE ===")
    grand = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
             "api_calls": 0, "wall_time": 0.0, "gen_time": 0.0}
    for r in results:
        t = r.get("totals", {})
        speed = t.get('completion_tokens', 0) / max(t.get('gen_time', 1e-9), 1e-9)
        print(f"  {r['instance_id']:25s} prompt={t.get('prompt_tokens', 0):>7d} "
              f"completion={t.get('completion_tokens', 0):>7d} "
              f"calls={t.get('api_calls', 0):>3d} "
              f"wall={t.get('wall_time', 0):>6.1f}s "
              f"speed={speed:>5.1f}tok/s")
        for k in grand:
            grand[k] += t.get(k, 0)
    avg_speed = grand['completion_tokens'] / max(grand['gen_time'], 1e-9)
    print(f"  TOTAL{'':>20s} prompt={grand['prompt_tokens']:>7d} "
          f"completion={grand['completion_tokens']:>7d} "
          f"calls={grand['api_calls']:>3d} "
          f"wall={grand['wall_time']:>6.1f}s "
          f"avg_speed={avg_speed:>5.1f}tok/s")
    print(f"\nModel load: {load_time:.1f}s")
    print(f"Total wall (excl load): {total_wall:.1f}s = {total_wall/60:.1f}min")
    print(f"Run dir: {run_dir}")


if __name__ == "__main__":
    main()
