"""
DataGuardian — Baseline Inference Script
Uses OpenAI-compatible client with chain-of-thought reasoning.
Emits strict [START] [STEP] [END] JSON logs as required.
"""

import os
import json
from openai import OpenAI
from env import DataGuardianEnv, Action
from tasks import TASKS

# ── Environment variables (mandatory) ────────────────────────
API_BASE_URL = os.environ.get("API_BASE_URL", "https://api.openai.com/v1")
MODEL_NAME   = os.environ.get("MODEL_NAME",   "gpt-4o-mini")
HF_TOKEN     = os.environ.get("HF_TOKEN",     "")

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
- flag_type_error      : value is wrong data type (e.g. string where integer expected)
- flag_duplicate       : this row is a duplicate of another row
- flag_outlier         : value is statistically extreme / impossible
- flag_format_error    : value has wrong format (e.g. bad email, wrong date format)
- fix_impute_mean      : fill null numeric value with column mean
- fix_impute_mode      : fill null categorical/string value with most common value
- fix_standardize_format: reformat value to standard format
- fix_remove_duplicate : mark row for removal as it's a duplicate
- fix_clip_outlier     : clip extreme numeric value to a reasonable bound
- mark_clean           : cell has no issues, it is fine

Think step by step, then output ONLY a JSON object like:
{"decision": "flag_null", "confidence": 0.95}

No explanation outside the JSON."""


def llm_agent(obs) -> Action:
    cell = obs.current_cell
    user_msg = f"""Dataset: {obs.dataset_name}
Column: {cell.column}  (expected type: {cell.expected_type})
Row index: {cell.row_index}
Value: {repr(cell.value)}
Task context: Step {obs.step_number}/{obs.total_rows * obs.total_columns} | Issues found so far: {obs.issues_found_so_far}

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
        # Strip markdown fences if model adds them
        raw = raw.replace("```json", "").replace("```", "").strip()
        parsed = json.loads(raw)
        decision = parsed.get("decision", "mark_clean")
        confidence = float(parsed.get("confidence", 0.5))
        if decision not in VALID_DECISIONS:
            decision = "mark_clean"
    except Exception:
        decision = "mark_clean"
        confidence = 0.0

    return Action(decision=decision, confidence=confidence)


def run_inference():
    all_results = []

    for task in TASKS:
        task_id   = task["id"]
        task_name = task["name"]
        difficulty = task["difficulty"]

        env = DataGuardianEnv(task_id=task_id)
        obs = env.reset()

        # ── [START] ──────────────────────────────────────────
        print(json.dumps({
            "type":       "START",
            "task_id":    task_id,
            "task_name":  task_name,
            "difficulty": difficulty,
        }))

        step_num     = 0
        total_reward = 0.0

        while True:
            action = llm_agent(obs)
            prev_obs = obs
            obs, reward, done, info = env.step(action)
            total_reward += reward.value

            # ── [STEP] ───────────────────────────────────────
            print(json.dumps({
                "type":             "STEP",
                "task_id":          task_id,
                "step":             step_num,
                "column":           prev_obs.current_cell.column,
                "row_index":        prev_obs.current_cell.row_index,
                "value":            str(prev_obs.current_cell.value),
                "action":           action.decision,
                "confidence":       action.confidence,
                "reward":           reward.value,
                "reason":           reward.reason,
                "cumulative_score": round(total_reward / (step_num + 1), 4),
            }))

            step_num += 1
            if done:
                break

        final_score = round(total_reward / step_num, 4) if step_num else 0.0
        all_results.append({"task_id": task_id, "score": final_score})

        # ── [END] ────────────────────────────────────────────
        print(json.dumps({
            "type":        "END",
            "task_id":     task_id,
            "task_name":   task_name,
            "difficulty":  difficulty,
            "final_score": final_score,
            "steps_taken": step_num,
        }))

    avg = round(sum(r["score"] for r in all_results) / len(all_results), 4)

    # ── Final summary END ────────────────────────────────────
    print(json.dumps({
        "type":          "END",
        "task_id":       "all",
        "results":       all_results,
        "average_score": avg,
    }))


if __name__ == "__main__":
    run_inference()
