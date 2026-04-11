"""
DataGuardian — Tasks and Graders
Returns scores strictly between 0 and 1.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

TASKS = [
    {"id": 1, "name": "issue_detection",     "difficulty": "easy"},
    {"id": 2, "name": "detect_and_fix",      "difficulty": "medium"},
    {"id": 3, "name": "full_pipeline_audit", "difficulty": "hard"},
]

def grade_task(task_id: int, agent_fn=None) -> float:
    """Returns float strictly between 0 and 1. Never 0.0 or 1.0."""
    from server.datagurdian_environment import DataGuardianEnvironment
    from models import DataGuardianAction

    def default_agent(obs):
        cell = obs.current_cell
        val, col, typ = cell.value, cell.column, cell.expected_type
        if val is None:
            d = "fix_impute_mean" if typ in ("integer","float") else "fix_impute_mode"
        elif typ=="integer" and isinstance(val,str) and not val.lstrip("-").isdigit():
            d = "flag_type_error"
        elif typ=="email" and isinstance(val,str) and "@" not in val:
            d = "fix_standardize_format"
        elif typ=="date" and isinstance(val,str) and ("/" in val or "2099" in val):
            d = "fix_standardize_format"
        elif col in ("age","purchase_amount","salary") and isinstance(val,(int,float)) and (val<0 or val>100000):
            d = "fix_clip_outlier"
        elif isinstance(val,str) and val.strip()=="" :
            d = "fix_standardize_format"
        elif isinstance(val,str) and val.startswith("$"):
            d = "fix_standardize_format"
        else:
            d = "mark_clean"
        return DataGuardianAction(decision=d, confidence=0.9)

    fn = agent_fn if agent_fn is not None else default_agent
    env = DataGuardianEnvironment()
    obs = env.reset(task_id=task_id)
    total, steps = 0.0, 0

    while not obs.done and steps < 500:
        try:
            act = fn(obs)
            if not isinstance(act, DataGuardianAction):
                act = DataGuardianAction(decision="mark_clean", confidence=0.5)
        except Exception:
            act = DataGuardianAction(decision="mark_clean", confidence=0.5)
        obs = env.step(act)
        r = float(obs.reward) if obs.reward is not None else 0.5
        # clamp strictly between 0 and 1
        r = max(0.1, min(0.9, r))
        total += r
        steps += 1

    if steps == 0:
        return 0.5
    score = total / steps
    # Final hard clamp — STRICTLY between 0 and 1
    score = max(0.1, min(0.9, score))
    return float(score)
