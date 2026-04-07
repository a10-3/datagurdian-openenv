"""
DataGuardian — Baseline Inference Script
Uses OpenAI-compatible client with chain-of-thought reasoning.
Emits [START]/[STEP]/[END] structured stdout logs as required.
"""

import os
import json
import sys
import requests
from openai import OpenAI

# ── Environment variables (mandatory) ────────────────────────
API_BASE_URL = os.environ.get("API_BASE_URL", "https://api.openai.com/v1")
MODEL_NAME   = os.environ.get("MODEL_NAME",   "gpt-4o-mini")
HF_TOKEN     = os.environ.get("HF_TOKEN")  # No default — required

# ── Space URL ─────────────────────────────────────────────────
SPACE_URL = os.environ.get(
    "SPACE_URL",
    "https://akansha10-datagurdian-openenv.hf.space"
).rstrip("/")

client = OpenAI(
    base_url=API_BASE_URL,
    api_key=HF_TOKEN if HF_TOKEN else "dummy-key",
)

VALID_DECISIONS = [
    "flag_null", "flag_type_error", "flag_duplicate",
    "flag_outlier", "flag_format_error",
    "fix_impute_mean", "fix_impute_mode", "fix_standardize_format",
    "fix_remove_duplicate", "fix_clip_outlier", "mark_clean",
]

SYSTEM_PROMPT = """You are DataGuardian, an expert senior data engineer.
Your job is to inspect data cells one by one and decide the correct action.

Available actions:
- flag_null            : cell value is missing/None
- flag_type_error      : value is wrong data type
- flag_duplicate       : this row is a duplicate of another row
- flag_outlier         : value is statistically extreme/impossible
- flag_format_error    : bad format (email, phone, date, etc.)
- fix_impute_mean      : fill null numeric with column mean
- fix_impute_mode      : fill null string with most common value
- fix_standardize_format: reformat to standard format
- fix_remove_duplicate : mark row for removal
- fix_clip_outlier     : clip extreme value to valid range
- mark_clean           : cell has no issues

Output ONLY a JSON object like:
{"decision": "flag_null", "confidence": 0.95}

No explanation outside the JSON."""


def call_llm(obs: dict) -> dict:
    """Send observation to LLM, get back action decision."""
    cell = obs.get("current_cell", {})
    user_msg = f"""Dataset: {obs.get('dataset_name', 'unknown')}
Column: {cell.get('column')}  (expected type: {cell.get('expected_type')})
Row index: {cell.get('row_index')}
Value: {repr(cell.get('value'))}
Step: {obs.get('step_number')} | Issues found so far: {obs.get('issues_found_so_far')}

What is the correct action for this cell?"""

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": user_msg},
            ],
            max_tokens=60,
            temperature=0,
        )
        raw = response.choices[0].message.content.strip()
        raw = raw.replace("```json", "").replace("```", "").strip()
        parsed = json.loads(raw)
        decision = parsed.get("decision", "mark_clean")
        confidence = float(parsed.get("confidence", 0.5))
        if decision not in VALID_DECISIONS:
            decision = "mark_clean"
    except Exception:
        decision = "mark_clean"
        confidence = 0.0

    return {"decision": decision, "confidence": confidence}


TASKS = [
    {"id": 1, "name": "Issue Detection",     "difficulty": "easy"},
    {"id": 2, "name": "Detect & Fix",        "difficulty": "medium"},
    {"id": 3, "name": "Full Pipeline Audit", "difficulty": "hard"},
]


def run_inference():
    all_results = []

    for task in TASKS:
        task_id    = task["id"]
        task_name  = task["name"]
        difficulty = task["difficulty"]

        # Reset environment via HTTP
        try:
            reset_resp = requests.post(
                f"{SPACE_URL}/reset",
                json={"task_id": task_id},
                timeout=30
            )
            obs = reset_resp.json()
        except Exception as e:
            print(f"[START] task={task_name} error=failed_to_reset", flush=True)
            continue

        # ── [START] — required format ─────────────────────────
        print(f"[START] task={task_name}", flush=True)

        step_num     = 0
        total_reward = 0.0

        while True:
            # LLM decides action
            action = call_llm(obs)

            # Send action to environment via HTTP
            try:
                step_resp = requests.post(
                    f"{SPACE_URL}/step",
                    json={
                        "task_id":    task_id,
                        "decision":   action["decision"],
                        "confidence": action["confidence"],
                    },
                    timeout=30
                )
                result = step_resp.json()
            except Exception:
                break

            reward = result["reward"]["value"]
            done   = result["done"]
            total_reward += reward

            # ── [STEP] — required format ──────────────────────
            print(
                f"[STEP] step={step_num} "
                f"reward={reward}",
                flush=True
            )

            step_num += 1
            obs = result["observation"]

            if done:
                break

        final_score = round(total_reward / step_num, 4) if step_num else 0.0
        all_results.append({"task_id": task_id, "score": final_score})

        # ── [END] — required format ───────────────────────────
        print(
            f"[END] task={task_name} "
            f"score={final_score} "
            f"steps={step_num}",
            flush=True
        )

    avg = round(sum(r["score"] for r in all_results) / len(all_results), 4) if all_results else 0.0

    # Final summary END
    print(f"[END] task=all score={avg} steps=0", flush=True)


if __name__ == "__main__":
    run_inference()
