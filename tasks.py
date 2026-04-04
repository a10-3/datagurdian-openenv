"""
DataGuardian — Task Definitions & Graders
3 tasks with programmatic graders scoring 0.0–1.0
"""

from env import DataGuardianEnv, Action

TASKS = [
    {
        "id": 1,
        "name": "Issue Detection",
        "difficulty": "easy",
        "description": (
            "Inspect 4 rows of a customer dataset and flag data quality issues. "
            "Issues include nulls, type errors, duplicates. Mark clean cells correctly."
        ),
        "success_threshold": 0.7,
    },
    {
        "id": 2,
        "name": "Detect & Fix",
        "difficulty": "medium",
        "description": (
            "Inspect 6 rows and both detect AND apply the correct fix: "
            "impute missing values, standardize formats, remove duplicates, clip outliers."
        ),
        "success_threshold": 0.65,
    },
    {
        "id": 3,
        "name": "Full Pipeline Audit",
        "difficulty": "hard",
        "description": (
            "Full 12-row dataset audit. Agent must detect every issue type AND apply "
            "the optimal fix strategy across all columns. Requires near-perfect accuracy "
            "on nulls, type errors, duplicates, outliers, and format errors simultaneously."
        ),
        "success_threshold": 0.6,
    },
]


def grade_task(task_id: int, agent_fn, verbose: bool = False) -> float:
    """
    Run agent through a task and return normalized score 0.0–1.0.
    agent_fn: callable(Observation) -> Action
    """
    env = DataGuardianEnv(task_id=task_id)
    obs = env.reset()
    total_reward = 0.0
    steps = 0

    while True:
        action = agent_fn(obs)
        obs, reward, done, info = env.step(action)
        total_reward += reward.value
        steps += 1

        if verbose:
            print(f"  Step {steps}: {reward.reason} | reward={reward.value}")

        if done:
            break

    final_score = round(total_reward / steps, 4) if steps > 0 else 0.0
    return final_score


# ── Quick smoke test with dummy agent ────────────────────────
if __name__ == "__main__":
    def dummy_agent(obs):
        # Always marks everything clean — baseline to beat
        return Action(decision="mark_clean", confidence=0.5)

    print("=== DataGuardian Grader Smoke Test ===")
    for task in TASKS:
        score = grade_task(task["id"], dummy_agent, verbose=False)
        status = "PASS" if score >= task["success_threshold"] else "FAIL"
        print(f"Task {task['id']} ({task['difficulty']:6s}): score={score:.4f}  [{status}]")
