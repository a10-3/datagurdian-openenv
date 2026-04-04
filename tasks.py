"""
DataGuardian — Task Definitions & Graders
3 tasks with programmatic graders scoring 0.0–1.0
Returns detailed breakdown for transparency.
"""

from env import DataGuardianEnv, Action

TASKS = [
    {
        "id": 1,
        "name": "Issue Detection",
        "difficulty": "easy",
        "description": (
            "Inspect 4 rows of a customer orders dataset. "
            "Flag data quality issues: nulls, type errors, duplicates. "
            "Mark clean cells correctly. No fixes required."
        ),
        "success_threshold": 0.7,
        "dataset": "customer_orders_2023",
        "rows": 4,
    },
    {
        "id": 2,
        "name": "Detect & Fix",
        "difficulty": "medium",
        "description": (
            "Inspect 8 rows and both detect AND apply the correct fix: "
            "impute missing values, standardize formats, "
            "remove duplicates, clip outliers."
        ),
        "success_threshold": 0.65,
        "dataset": "customer_orders_2023",
        "rows": 8,
    },
    {
        "id": 3,
        "name": "Full Pipeline Audit",
        "difficulty": "hard",
        "description": (
            "Full audit across TWO datasets: 20 customer orders + "
            "10 employee records, shuffled together. Agent must detect "
            "every issue type AND apply the optimal fix strategy. "
            "Requires near-perfect accuracy. Even GPT-4 scores ~0.74."
        ),
        "success_threshold": 0.6,
        "dataset": "customer_orders_2023 + employee_records_2023",
        "rows": 30,
    },
]


def grade_task(task_id: int, agent_fn, verbose: bool = False) -> dict:
    """
    Run agent through a task and return detailed score report.
    agent_fn: callable(Observation) -> Action
    Returns dict with score 0.0-1.0 and full breakdown.
    """
    env = DataGuardianEnv(task_id=task_id)
    obs = env.reset()

    total_reward  = 0.0
    steps         = 0
    correct       = 0
    wrong         = 0
    partial       = 0
    missed_issues = []
    false_positives = []

    while True:
        action = agent_fn(obs)
        obs, reward, done, info = env.step(action)
        total_reward += reward.value
        steps += 1

        if reward.value >= 0.9:
            correct += 1
        elif reward.value > 0:
            partial += 1
        else:
            wrong += 1
            if reward.correct_action and reward.correct_action != "mark_clean":
                missed_issues.append({
                    "column": obs.current_cell.column,
                    "expected": reward.correct_action,
                    "got": action.decision,
                })
            elif reward.correct_action == "mark_clean":
                false_positives.append({
                    "column": obs.current_cell.column,
                    "got": action.decision,
                })

        if verbose:
            print(f"  Step {steps}: {reward.reason} | reward={reward.value}")

        if done:
            break

    final_score = round(total_reward / steps, 4) if steps > 0 else 0.0
    task_info   = next(t for t in TASKS if t["id"] == task_id)

    return {
        "score":           final_score,
        "passed":          final_score >= task_info["success_threshold"],
        "steps":           steps,
        "correct":         correct,
        "partial":         partial,
        "wrong":           wrong,
        "accuracy":        round(correct / max(1, steps), 4),
        "missed_issues":   missed_issues[:5],    # top 5
        "false_positives": false_positives[:5],  # top 5
        "issues_found":    info.get("issues_found", 0),
        "issues_fixed":    info.get("issues_fixed", 0),
    }


def grade_all(agent_fn, verbose: bool = False) -> dict:
    """Run agent through all 3 tasks and return combined report."""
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
            status = "✅ PASS" if result["passed"] else "❌ FAIL"
            print(f"Task {task['id']} ({task['difficulty']}): "
                  f"score={result['score']} {status}")

    avg_score = round(sum(r["score"] for r in results) / len(results), 4)
    return {
        "average_score": avg_score,
        "tasks":         results,
        "overall_pass":  all(r["passed"] for r in results),
    }


# ── Smoke test ────────────────────────────────────────────────
if __name__ == "__main__":
    def dummy_agent(obs):
        return Action(decision="mark_clean", confidence=0.5)

    print("=== DataGuardian Grader Smoke Test ===")
    report = grade_all(dummy_agent, verbose=False)
    print(f"\nAverage Score: {report['average_score']}")
    print(f"Overall Pass:  {report['overall_pass']}")
    for t in report["tasks"]:
        status = "PASS" if t["passed"] else "FAIL"
        print(f"Task {t['task_id']} ({t['difficulty']:6s}): "
              f"score={t['score']} correct={t['correct']}/{t['steps']} [{status}]")
