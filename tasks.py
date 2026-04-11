"""
DataGuardian — Task Definitions & Graders
Final score is ALWAYS strictly between 0 and 1 (never 0.0 or 1.0).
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
        "description": "Detect nulls, type errors, duplicates in 4 rows.",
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
        "description": "Full audit: 20 customer + 10 employee rows shuffled.",
        "success_threshold": 0.5,
    },
]


def _clamp(score: float) -> float:
    """
    Ensure score is STRICTLY between 0 and 1.
    Never returns exactly 0.0 or 1.0.
    """
    # Clamp to (0.01, 0.99)
    return max(0.01, min(0.99, round(score, 4)))


def grade_task(task_id: int, agent_fn, verbose: bool = False) -> dict:
    """
    Run agent through a task. Returns score strictly between 0 and 1.
    agent_fn: callable(Observation) -> Action
    """
    env = DataGuardianEnvironment()
    obs = env.reset(task_id=task_id)

    total_reward = 0.0
    steps = 0
    correct = 0
    wrong = 0
    partial = 0

    while True:
        action = agent_fn(obs)
        obs = env.step(action)
        reward = obs.reward or 0.05
        total_reward += reward
        steps += 1

        if reward >= 0.8:
            correct += 1
        elif reward > 0.1:
            partial += 1
        else:
            wrong += 1

        if verbose:
            print(f"  Step {steps}: reward={reward:.4f}")

        if obs.done:
            break

    # Calculate raw score
    raw_score = total_reward / steps if steps > 0 else 0.5

    # CRITICAL: clamp to strictly (0, 1) — never 0.0 or 1.0
    final_score = _clamp(raw_score)

    task_info = next(t for t in TASKS if t["id"] == task_id)

    return {
        "score":    final_score,
        "passed":   final_score > task_info["success_threshold"],
        "steps":    steps,
        "correct":  correct,
        "partial":  partial,
        "wrong":    wrong,
        "accuracy": round(correct / max(1, steps), 4),
    }


def grade_all(agent_fn, verbose: bool = False) -> dict:
    """Run all 3 tasks. All scores strictly between 0 and 1."""
    results = []
    for task in TASKS:
        result = grade_task(task["id"], agent_fn, verbose)
        results.append({
            "task_id":    task["id"],
            "name":       task["name"],
            "difficulty": task["difficulty"],
            **result,
        })
        if verbose:
            status = "PASS" if result["passed"] else "FAIL"
            print(f"Task {task['id']}: score={result['score']} [{status}]")

    avg = _clamp(
        sum(r["score"] for r in results) / len(results)
    )

    return {
        "average_score": avg,
        "tasks":         results,
        "overall_pass":  all(r["passed"] for r in results),
    }


if __name__ == "__main__":
    def dummy_agent(obs):
        return DataGuardianAction(decision="mark_clean", confidence=0.5)

    print("=== DataGuardian Grader Smoke Test ===")
    report = grade_all(dummy_agent, verbose=False)
    print(f"Average Score: {report['average_score']}")
    for t in report["tasks"]:
        print(f"Task {t['task_id']} ({t['difficulty']}): score={t['score']}")
