"""
DataGuardian — Baseline Inference Script
Scores always strictly between 0 and 1 (never 0.0 or 1.0).
"""

import os
import json
import requests
from openai import OpenAI

# ── Environment variables ─────────────────────────────────────
API_BASE_URL = os.getenv("API_BASE_URL", "https://api.openai.com/v1")
MODEL_NAME   = os.getenv("MODEL_NAME",   "gpt-4.1-mini")
HF_TOKEN     = os.getenv("HF_TOKEN")

if HF_TOKEN is None:
    raise ValueError("HF_TOKEN environment variable is required")

SPACE_URL = os.getenv(
    "SPACE_URL",
    "https://akansha10-datagurdian-openenv.hf.space"
).rstrip("/")

client = OpenAI(base_url=API_BASE_URL, api_key=HF_TOKEN)

VALID_DECISIONS = [
    "flag_null", "flag_type_error", "flag_duplicate",
    "flag_outlier", "flag_format_error",
    "fix_impute_mean", "fix_impute_mode",
    "fix_standardize_format", "fix_remove_duplicate",
    "fix_clip_outlier", "mark_clean",
]

SYSTEM_PROMPT = """You are DataGuardian, an expert data engineer.
Inspect the data cell and choose the correct action from:
flag_null, flag_type_error, flag_duplicate, flag_outlier, flag_format_error,
fix_impute_mean, fix_impute_mode, fix_standardize_format,
fix_remove_duplicate, fix_clip_outlier, mark_clean

Output ONLY valid JSON: {"decision": "flag_null", "confidence": 0.95}"""


def _clamp(score: float) -> float:
    """Ensure score is strictly between 0 and 1."""
    return max(0.01, min(0.99, round(score, 4)))


def call_llm(obs: dict) -> str:
    cell = obs.get("current_cell", {})
    prompt = (
        f"Dataset: {obs.get('dataset_name', 'unknown')}\n"
        f"Column: {cell.get('column')} "
        f"(expected type: {cell.get('expected_type')})\n"
        f"Row index: {cell.get('row_index')}\n"
        f"Value: {repr(cell.get('value'))}\n"
        f"What is the correct action?"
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
    task_id    = task["id"]
    task_name  = task["name"]
    rewards    = []
    steps      = 0
    last_error = "null"

    # [START]
    print(
        f"[START] task={task_name} "
        f"env=datagurdian-openenv "
        f"model={MODEL_NAME}",
        flush=True
    )

    try:
        reset_resp = requests.post(
            f"{SPACE_URL}/reset",
            json={"task_id": task_id},
            timeout=30,
        )
        obs = reset_resp.json()
    except Exception as e:
        print(f"[END] success=false steps=0 rewards=0.05", flush=True)
        return 0.05  # never 0.0

    while True:
        action = call_llm(obs)

        try:
            step_resp = requests.post(
                f"{SPACE_URL}/step",
                json={"task_id": task_id, "decision": action, "confidence": 0.9},
                timeout=30,
            )
            result     = step_resp.json()
            reward     = float(result.get("reward", {}).get("value", 0.05))
            done       = bool(result.get("done", False))
            last_error = "null"
        except Exception as e:
            reward     = 0.05  # never 0.0
            done       = True
            last_error = str(e)[:50]
            result     = {}

        # Clamp individual reward too
        reward = max(0.01, min(0.99, reward))
        rewards.append(reward)
        steps += 1
        done_str = "true" if done else "false"

        # [STEP]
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

    # Final score — strictly between 0 and 1
    raw_score   = sum(rewards) / len(rewards) if rewards else 0.5
    final_score = _clamp(raw_score)
    success     = final_score > 0.5
    success_str = "true" if success else "false"
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)

    # [END]
    print(
        f"[END] success={success_str} "
        f"steps={steps} "
        f"rewards={rewards_str}",
        flush=True
    )

    return final_score


def run_inference():
    for task in TASKS:
        run_task(task)


if __name__ == "__main__":
    run_inference()
