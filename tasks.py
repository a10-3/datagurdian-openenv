"""
DataGuardian — Task Definitions and Graders
grade_task returns a FLOAT strictly between 0 and 1.
Never returns 0.0 or 1.0 exactly.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from server.datagurdian_environment import DataGuardianEnvironment
from models import DataGuardianAction

TASKS = [
    {
        "id": 1,
        "name": "issue_detection",
        "difficulty": "easy",
        "description": "Detect data quality issues in 4 rows.",
        "success_threshold": 0.5,
    },
    {
        "id": 2,
        "name": "detect_and_fix",
        "difficulty": "medium",
        "description": "Detect and fix issues across 8 rows.",
        "success_threshold": 0.5,
    },
    {
        "id": 3,
        "name": "full_pipeline_audit",
        "difficulty": "hard",
        "description": "Full audit across 30 rows, 2 datasets.",
        "success_threshold": 0.5,
    },
]


def _safe(v) -> float:
    """
    Return float STRICTLY between 0 and 1.
    Never returns 0.0 or 1.0.
    """
    try:
        f = float(v)
    except Exception:
        return 0.5
    if f <= 0.0:
        return 0.1
    if f >= 1.0:
        return 0.9
    f = round(f, 4)
    if f <= 0.0:
        return 0.1
    if f >= 1.0:
        return 0.9
    return f


def grade_task(task_id: int, agent_fn=None, verbose: bool = False) -> float:
    """
    Run agent through task. Returns FLOAT strictly between 0 and 1.
    Never returns exactly 0.0 or 1.0.

    Args:
        task_id: 1, 2, or 3
        agent_fn: callable(obs) -> DataGuardianAction
                  If None, uses built-in smart agent
        verbose: print step details

    Returns:
        float in open interval (0, 1)
    """
    env = DataGuardianEnvironment()
    obs = env.reset(task_id=task_id)

    # Use built-in smart agent if none provided
    if agent_fn is None:
        agent_fn = _smart_agent

    total_reward = 0.0
    steps        = 0

    while not obs.done:
        try:
            action = agent_fn(obs)
            # Handle both DataGuardianAction and string returns
            if isinstance(action, str):
                action = DataGuardianAction(
                    decision=action, confidence=0.9
                )
        except Exception:
            action = DataGuardianAction(
                decision="mark_clean", confidence=0.5
            )

        obs   = env.step(action)
        r     = obs.reward if obs.reward is not None else 0.5
        r     = _safe(r)
        total_reward += r
        steps        += 1

        if verbose:
            print(f"  Step {steps}: reward={r:.4f}")

        if steps > 500:  # safety limit
            break

    # Calculate final score
    if steps == 0:
        return 0.5  # no steps — return middle value

    raw   = total_reward / steps
    score = _safe(raw)

    if verbose:
        print(f"Task {task_id}: raw={raw:.4f} score={score:.4f}")

    return score  # always a float, always strictly between 0 and 1


def _smart_agent(obs) -> DataGuardianAction:
    """Built-in heuristic agent used when no agent_fn provided."""
    cell = obs.current_cell
    val  = cell.value
    col  = cell.column
    typ  = cell.expected_type

    if val is None:
        dec = "fix_impute_mean" if typ in ("integer","float") else "fix_impute_mode"
    elif typ == "integer" and isinstance(val, str):
        try:
            int(val)
            dec = "mark_clean"
        except ValueError:
            dec = "flag_type_error"
    elif typ == "email" and isinstance(val, str) and "@" not in val:
        dec = "fix_standardize_format"
    elif typ == "date" and isinstance(val, str) and ("/" in val or val.startswith("2099")):
        dec = "fix_standardize_format"
    elif col in ("age", "purchase_amount", "salary") and isinstance(val, (int, float)):
        if val < 0 or val > 100000:
            dec = "fix_clip_outlier"
        else:
            dec = "mark_clean"
    elif isinstance(val, str) and val.startswith("$"):
        dec = "fix_standardize_format"
    else:
        dec = "mark_clean"

    return DataGuardianAction(decision=dec, confidence=0.9)


def grade_all(agent_fn=None, verbose: bool = False) -> dict:
    """Run all 3 tasks. All scores strictly between 0 and 1."""
    results = []
    for task in TASKS:
        score = grade_task(task["id"], agent_fn, verbose)
        results.append({
            "task_id":    task["id"],
            "name":       task["name"],
            "difficulty": task["difficulty"],
            "score":      score,  # always strictly between 0 and 1
            "passed":     score > task["success_threshold"],
        })

    avg = _safe(sum(r["score"] for r in results) / len(results))
    return {
        "average_score": avg,
        "tasks":         results,
        "overall_pass":  all(r["passed"] for r in results),
    }


if __name__ == "__main__":
    print("=== DataGuardian Grader Test ===")
    report = grade_all(verbose=False)
    print(f"Average: {report['average_score']}")
    for t in report["tasks"]:
        valid = 0.0 < t["score"] < 1.0
        print(
            f"Task {t['task_id']} ({t['difficulty']}): "
            f"score={t['score']} valid={valid}"
        )
