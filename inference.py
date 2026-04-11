"""
DataGuardian — Baseline Inference Script
Follows exact OpenEnv hackathon output specification.
Output format: [START]/[STEP]/[END] to stdout with flush=True
"""

import os
import json
import requests
from openai import OpenAI

# ── Environment variables ─────────────────────────────────────
# API_BASE_URL and MODEL_NAME MUST have defaults per spec
API_BASE_URL = os.getenv("API_BASE_URL", "https://api.openai.com/v1")
MODEL_NAME   = os.getenv("MODEL_NAME",   "gpt-4.1-mini")
HF_TOKEN     = os.getenv("HF_TOKEN")

# HF_TOKEN is mandatory — raise error if missing per spec
if HF_TOKEN is None:
    raise ValueError("HF_TOKEN environment variable is required")

# Space URL for HTTP calls to environment
SPACE_URL = os.getenv(
    "SPACE_URL",
    "https://akansha10-datagurdian-openenv.hf.space"
).rstrip("/")

# ── OpenAI client (mandatory per spec) ───────────────────────
client = OpenAI(
    base_url=API_BASE_URL,
    api_key=HF_TOKEN,
)

VALID_DECISIONS = [
    "flag_null", "flag_type_error", "flag_duplicate",
    "flag_outlier", "flag_format_error",
    "fix_impute_mean", "fix_impute_mode",
    "fix_standardize_format", "fix_remove_duplicate",
    "fix_clip_outlier", "mark_clean",
]

SYSTEM_PROMPT = """You are DataGuardian, an expert senior data engineer.
Inspect the data cell described and choose the correct action.

Available actions:
- flag_null: value is missing/None
- flag_type_error: value is wrong data type
- flag_duplicate: this row is a duplicate
- flag_outlier: value is extreme or impossible
- flag_format_error: bad format (email, phone, date)
- fix_impute_mean: fill null numeric with mean
- fix_impute_mode: fill null string with mode
- fix_standardize_format: reformat to standard
- fix_remove_duplicate: mark for removal
- fix_clip_outlier: clip to valid range
- mark_clean: cell has no issues

Respond ONLY with valid JSON: {"decision": "action_name", "confidence": 0.95}"""


def call_llm(obs: dict) -> str:
    """Call LLM via OpenAI client. Returns action string."""
    cell = obs.get("current_cell", {})
    prompt = (
        f"Dataset: {obs.get('dataset_name', 'unknown')}\n"
        f"Column: {cell.get('column')} "
        f"(expected type: {cell.get('expected_type')})\n"
        f"Row index: {cell.get('row_index')}\n"
        f"Value: {repr(cell.get('value'))}\n"
        f"What is the correct action for this cell?"
    )
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": prompt},
            ],
            max_tokens=60,
            temperature=0,
        )
        raw = response.choices[0].message.content.strip()
        raw = raw.replace("```json", "").replace("```", "").strip()
        parsed = json.loads(raw)
        decision = parsed.get("decision", "mark_clean")
        if decision not in VALID_DECISIONS:
            decision = "mark_clean"
        return decision
    except Exception:
        return "mark_clean"


TASKS = [
    {"id": 1, "name": "issue_detection",     "difficulty": "easy"},
    {"id": 2, "name": "detect_and_fix",      "difficulty": "medium"},
    {"id": 3, "name": "full_pipeline_audit", "difficulty": "hard"},
]


def run_task(task: dict) -> float:
    """
    Run one full episode. Emits [START]/[STEP]/[END] logs to stdout.
    Returns final score.
    """
    task_id   = task["id"]
    task_name = task["name"]
    rewards   = []
    steps     = 0
    obs       = {}
    last_error = "null"

    # ── [START] ───────────────────────────────────────────────
    print(
        f"[START] task={task_name} "
        f"env=datagurdian-openenv "
        f"model={MODEL_NAME}",
        flush=True
    )

    # Reset environment via HTTP
    try:
        reset_resp = requests.post(
            f"{SPACE_URL}/reset",
            json={"task_id": task_id},
            timeout=30,
        )
        obs = reset_resp.json()
    except Exception as e:
        last_error = str(e)[:50]
        print(
            f"[END] success=false steps=0 rewards=",
            flush=True
        )
        return 0.0

    # ── Episode loop ──────────────────────────────────────────
    while True:
        # LLM decides action
        action = call_llm(obs)

        # Step environment via HTTP
        try:
            step_resp = requests.post(
                f"{SPACE_URL}/step",
                json={
                    "task_id":    task_id,
                    "decision":   action,
                    "confidence": 0.9,
                },
                timeout=30,
            )
            result     = step_resp.json()
            reward     = float(result.get("reward", {}).get("value", 0.0))
            done       = bool(result.get("done", False))
            last_error = "null"
        except Exception as e:
            reward     = 0.0
            done       = True
            last_error = str(e)[:50]
            result     = {}

        rewards.append(reward)
        steps += 1
        done_str = "true" if done else "false"

        # ── [STEP] ────────────────────────────────────────────
        print(
            f"[STEP] step={steps} "
            f"action={action} "
            f"reward={reward:.2f} "
            f"done={done_str} "
            f"error={last_error}",
            flush=True
        )

        obs = result.get("observation", obs)

        if done:
            break

    # Compute final score
    final_score = sum(rewards) / len(rewards) if rewards else 0.0
    success     = final_score >= 0.6
    success_str = "true" if success else "false"
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)

    # ── [END] ─────────────────────────────────────────────────
    print(
        f"[END] success={success_str} "
        f"steps={steps} "
        f"rewards={rewards_str}",
        flush=True
    )

    return final_score


def run_inference():
    """Run all 3 tasks sequentially."""
    for task in TASKS:
        run_task(task)


if __name__ == "__main__":
    run_inference()
