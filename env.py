"""
DataGuardian OpenEnv — Core Environment
A real-world data quality checking environment where an AI agent
acts as a senior data engineer inspecting and fixing messy datasets.
"""

from pydantic import BaseModel
from typing import Literal, Optional, Any
import copy
import json
import random

# ─────────────────────────────────────────────────────────────
# TYPED MODELS  (OpenEnv spec — Pydantic required)
# ─────────────────────────────────────────────────────────────

class DataCell(BaseModel):
    column: str
    row_index: int
    value: Any
    expected_type: str          # "string" | "integer" | "float" | "date" | "email"
    issue_type: Optional[str]   # None if clean

class Observation(BaseModel):
    current_cell: DataCell
    dataset_name: str
    total_rows: int
    total_columns: int
    issues_found_so_far: int
    issues_fixed_so_far: int
    step_number: int
    progress: float             # 0.0 → 1.0

class Action(BaseModel):
    decision: Literal[
        "flag_null",
        "flag_type_error",
        "flag_duplicate",
        "flag_outlier",
        "flag_format_error",
        "fix_impute_mean",
        "fix_impute_mode",
        "fix_standardize_format",
        "fix_remove_duplicate",
        "fix_clip_outlier",
        "mark_clean",
    ]
    confidence: float           # 0.0 – 1.0 how confident the agent is

class Reward(BaseModel):
    value: float
    reason: str
    correct_action: Optional[str]

# ─────────────────────────────────────────────────────────────
# REALISTIC MESSY DATASET  (customer orders table)
# ─────────────────────────────────────────────────────────────

RAW_DATASET = [
    # row 0 — clean row
    {"customer_id": 1001, "name": "Alice Johnson",   "email": "alice@example.com",  "age": 29,   "purchase_amount": 149.99, "signup_date": "2023-01-15"},
    # row 1 — null in purchase_amount
    {"customer_id": 1002, "name": "Bob Smith",       "email": "bob@example.com",    "age": 34,   "purchase_amount": None,   "signup_date": "2023-02-10"},
    # row 2 — wrong type (age is string)
    {"customer_id": 1003, "name": "Carol White",     "email": "carol@example.com",  "age": "twenty-five", "purchase_amount": 89.50, "signup_date": "2023-03-05"},
    # row 3 — duplicate of row 0
    {"customer_id": 1001, "name": "Alice Johnson",   "email": "alice@example.com",  "age": 29,   "purchase_amount": 149.99, "signup_date": "2023-01-15"},
    # row 4 — outlier purchase amount
    {"customer_id": 1004, "name": "Dave Brown",      "email": "dave@example.com",   "age": 45,   "purchase_amount": 999999, "signup_date": "2023-04-20"},
    # row 5 — bad email format
    {"customer_id": 1005, "name": "Eve Davis",       "email": "eve-not-an-email",   "age": 31,   "purchase_amount": 200.00, "signup_date": "2023-05-01"},
    # row 6 — null name
    {"customer_id": 1006, "name": None,              "email": "frank@example.com",  "age": 27,   "purchase_amount": 75.00,  "signup_date": "2023-06-15"},
    # row 7 — bad date format
    {"customer_id": 1007, "name": "Grace Lee",       "email": "grace@example.com",  "age": 38,   "purchase_amount": 320.00, "signup_date": "15/07/2023"},
    # row 8 — clean row
    {"customer_id": 1008, "name": "Henry Kim",       "email": "henry@example.com",  "age": 52,   "purchase_amount": 410.00, "signup_date": "2023-08-22"},
    # row 9 — negative age (outlier)
    {"customer_id": 1009, "name": "Iris Patel",      "email": "iris@example.com",   "age": -5,   "purchase_amount": 55.00,  "signup_date": "2023-09-10"},
    # row 10 — null email
    {"customer_id": 1010, "name": "Jake Wilson",     "email": None,                 "age": 41,   "purchase_amount": 180.00, "signup_date": "2023-10-05"},
    # row 11 — clean row
    {"customer_id": 1011, "name": "Karen Zhang",     "email": "karen@example.com",  "age": 36,   "purchase_amount": 95.00,  "signup_date": "2023-11-18"},
]

# Ground truth — what the correct action is for each (row, column) pair
GROUND_TRUTH = {
    # (row_index, column): correct_action
    (1,  "purchase_amount"): "flag_null",
    (2,  "age"):             "flag_type_error",
    (3,  "customer_id"):     "flag_duplicate",
    (4,  "purchase_amount"): "flag_outlier",
    (5,  "email"):           "flag_format_error",
    (6,  "name"):            "flag_null",
    (7,  "signup_date"):     "flag_format_error",
    (9,  "age"):             "flag_outlier",
    (10, "email"):           "flag_null",
}

FIX_GROUND_TRUTH = {
    (1,  "purchase_amount"): "fix_impute_mean",
    (2,  "age"):             "fix_impute_mode",
    (3,  "customer_id"):     "fix_remove_duplicate",
    (4,  "purchase_amount"): "fix_clip_outlier",
    (5,  "email"):           "fix_standardize_format",
    (6,  "name"):            "fix_impute_mode",
    (7,  "signup_date"):     "fix_standardize_format",
    (9,  "age"):             "fix_clip_outlier",
    (10, "email"):           "fix_impute_mode",
}

COLUMN_TYPES = {
    "customer_id":      "integer",
    "name":             "string",
    "email":            "email",
    "age":              "integer",
    "purchase_amount":  "float",
    "signup_date":      "date",
}

def _detect_issue(row_idx: int, col: str, value: Any) -> Optional[str]:
    return GROUND_TRUTH.get((row_idx, col))


def _build_cells(task_id: int):
    """Returns list of DataCell objects to inspect for this task."""
    cells = []
    rows = RAW_DATASET if task_id == 3 else RAW_DATASET[:6] if task_id == 2 else RAW_DATASET[:4]
    cols = list(COLUMN_TYPES.keys()) if task_id == 3 else ["purchase_amount", "age", "email", "name", "signup_date"]

    for row_idx, row in enumerate(rows):
        for col in (cols if task_id == 3 else cols):
            if col not in row:
                continue
            val = row[col]
            issue = _detect_issue(row_idx, col, val)
            cells.append(DataCell(
                column=col,
                row_index=row_idx,
                value=val,
                expected_type=COLUMN_TYPES[col],
                issue_type=issue,
            ))
    return cells


# ─────────────────────────────────────────────────────────────
# MAIN ENVIRONMENT CLASS
# ─────────────────────────────────────────────────────────────

class DataGuardianEnv:
    """
    OpenEnv-compliant environment for data quality checking.
    Task 1 (easy)   — detect issues only (flag actions)
    Task 2 (medium) — detect + fix issues
    Task 3 (hard)   — full pipeline: detect, fix, validate full dataset
    """

    def __init__(self, task_id: int = 1):
        assert task_id in (1, 2, 3), "task_id must be 1, 2, or 3"
        self.task_id = task_id
        self._cells: list[DataCell] = []
        self._step = 0
        self._issues_found = 0
        self._issues_fixed = 0
        self._done = False
        self._total_reward = 0.0

    # ── OpenEnv API ──────────────────────────────────────────

    def reset(self) -> Observation:
        self._cells = _build_cells(self.task_id)
        self._step = 0
        self._issues_found = 0
        self._issues_fixed = 0
        self._done = False
        self._total_reward = 0.0
        return self._make_obs()

    def step(self, action: Action) -> tuple[Observation, Reward, bool, dict]:
        if self._done:
            raise RuntimeError("Episode done — call reset() first.")

        cell = self._cells[self._step]
        reward, correct = self._score_action(cell, action)
        self._total_reward += reward.value

        if action.decision.startswith("flag_") and reward.value >= 0.8:
            self._issues_found += 1
        if action.decision.startswith("fix_") and reward.value >= 0.8:
            self._issues_fixed += 1

        self._step += 1
        self._done = self._step >= len(self._cells)

        return self._make_obs(), reward, self._done, {
            "total_reward": round(self._total_reward, 4),
            "issues_found": self._issues_found,
            "issues_fixed": self._issues_fixed,
        }

    def state(self) -> dict:
        return {
            "task_id":        self.task_id,
            "step":           self._step,
            "total_steps":    len(self._cells),
            "issues_found":   self._issues_found,
            "issues_fixed":   self._issues_fixed,
            "total_reward":   round(self._total_reward, 4),
            "done":           self._done,
        }

    # ── Internal helpers ─────────────────────────────────────

    def _make_obs(self) -> Observation:
        idx = min(self._step, len(self._cells) - 1)
        cell = self._cells[idx]
        total = len(self._cells)
        return Observation(
            current_cell=cell,
            dataset_name="customer_orders_2023",
            total_rows=len(RAW_DATASET),
            total_columns=len(COLUMN_TYPES),
            issues_found_so_far=self._issues_found,
            issues_fixed_so_far=self._issues_fixed,
            step_number=self._step,
            progress=round(self._step / total, 4) if total else 1.0,
        )

    def _score_action(self, cell: DataCell, action: Action) -> tuple[Reward, str]:
        key = (cell.row_index, cell.column)
        is_issue_cell = key in GROUND_TRUTH
        correct_flag = GROUND_TRUTH.get(key)
        correct_fix  = FIX_GROUND_TRUTH.get(key)

        dec = action.decision

        # Task 1 — detection only
        if self.task_id == 1:
            if not is_issue_cell:
                if dec == "mark_clean":
                    return Reward(value=1.0, reason="Correct — cell is clean.", correct_action="mark_clean"), "mark_clean"
                else:
                    return Reward(value=0.0, reason=f"Cell is clean but you flagged it as {dec}.", correct_action="mark_clean"), "mark_clean"
            else:
                if dec == correct_flag:
                    return Reward(value=1.0, reason=f"Correct detection: {dec}.", correct_action=correct_flag), correct_flag
                elif dec.startswith("flag_"):
                    return Reward(value=0.3, reason=f"Detected an issue but wrong type. Expected {correct_flag}.", correct_action=correct_flag), correct_flag
                else:
                    return Reward(value=0.0, reason=f"Missed the issue. Expected {correct_flag}.", correct_action=correct_flag), correct_flag

        # Task 2 — fix
        elif self.task_id == 2:
            if not is_issue_cell:
                if dec == "mark_clean":
                    return Reward(value=1.0, reason="Correct — cell is clean.", correct_action="mark_clean"), "mark_clean"
                else:
                    return Reward(value=0.0, reason="False positive fix on clean cell.", correct_action="mark_clean"), "mark_clean"
            else:
                if dec == correct_fix:
                    return Reward(value=1.0, reason=f"Perfect fix: {dec}.", correct_action=correct_fix), correct_fix
                elif dec.startswith("fix_"):
                    return Reward(value=0.4, reason=f"Applied a fix but not the best one. Expected {correct_fix}.", correct_action=correct_fix), correct_fix
                elif dec == correct_flag:
                    return Reward(value=0.5, reason="Detected correctly but didn't fix. Task 2 requires fixing.", correct_action=correct_fix), correct_fix
                else:
                    return Reward(value=0.0, reason=f"Wrong action. Expected {correct_fix}.", correct_action=correct_fix), correct_fix

        # Task 3 — full pipeline
        else:
            if not is_issue_cell:
                if dec == "mark_clean":
                    return Reward(value=1.0, reason="Correct — cell is clean.", correct_action="mark_clean"), "mark_clean"
                else:
                    return Reward(value=0.0, reason="False positive on clean cell.", correct_action="mark_clean"), "mark_clean"
            else:
                if dec == correct_fix:
                    return Reward(value=1.0, reason=f"Full pipeline correct: {dec}.", correct_action=correct_fix), correct_fix
                elif dec == correct_flag:
                    return Reward(value=0.6, reason="Correct detection but Task 3 requires fix too.", correct_action=correct_fix), correct_fix
                elif dec.startswith("fix_"):
                    return Reward(value=0.3, reason=f"Fixed but wrong strategy. Best: {correct_fix}.", correct_action=correct_fix), correct_fix
                else:
                    return Reward(value=0.0, reason=f"Missed. Expected {correct_fix}.", correct_action=correct_fix), correct_fix
