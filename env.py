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
    expected_type: str
    issue_type: Optional[str]

class Observation(BaseModel):
    current_cell: DataCell
    dataset_name: str
    total_rows: int
    total_columns: int
    issues_found_so_far: int
    issues_fixed_so_far: int
    false_positives_so_far: int
    step_number: int
    progress: float

class Action(BaseModel):
    decision: Literal[
        "flag_null", "flag_type_error", "flag_duplicate",
        "flag_outlier", "flag_format_error",
        "fix_impute_mean", "fix_impute_mode",
        "fix_standardize_format", "fix_remove_duplicate",
        "fix_clip_outlier", "mark_clean",
    ]
    confidence: float

class Reward(BaseModel):
    value: float
    reason: str
    correct_action: Optional[str]

# ─────────────────────────────────────────────────────────────
# DATASET 1 — Customer Orders (12 rows, rich issues)
# ─────────────────────────────────────────────────────────────

CUSTOMER_DATASET = [
    # row 0 — clean
    {"customer_id": 1001, "name": "Alice Johnson",   "email": "alice@example.com",    "age": 29,          "purchase_amount": 149.99,  "signup_date": "2023-01-15"},
    # row 1 — null purchase_amount
    {"customer_id": 1002, "name": "Bob Smith",       "email": "bob@example.com",      "age": 34,          "purchase_amount": None,    "signup_date": "2023-02-10"},
    # row 2 — age is string
    {"customer_id": 1003, "name": "Carol White",     "email": "carol@example.com",    "age": "twenty-five","purchase_amount": 89.50,  "signup_date": "2023-03-05"},
    # row 3 — duplicate of row 0
    {"customer_id": 1001, "name": "Alice Johnson",   "email": "alice@example.com",    "age": 29,          "purchase_amount": 149.99,  "signup_date": "2023-01-15"},
    # row 4 — outlier purchase
    {"customer_id": 1004, "name": "Dave Brown",      "email": "dave@example.com",     "age": 45,          "purchase_amount": 999999,  "signup_date": "2023-04-20"},
    # row 5 — bad email
    {"customer_id": 1005, "name": "Eve Davis",       "email": "eve-not-an-email",     "age": 31,          "purchase_amount": 200.00,  "signup_date": "2023-05-01"},
    # row 6 — null name
    {"customer_id": 1006, "name": None,              "email": "frank@example.com",    "age": 27,          "purchase_amount": 75.00,   "signup_date": "2023-06-15"},
    # row 7 — bad date format
    {"customer_id": 1007, "name": "Grace Lee",       "email": "grace@example.com",    "age": 38,          "purchase_amount": 320.00,  "signup_date": "15/07/2023"},
    # row 8 — clean
    {"customer_id": 1008, "name": "Henry Kim",       "email": "henry@example.com",    "age": 52,          "purchase_amount": 410.00,  "signup_date": "2023-08-22"},
    # row 9 — negative age
    {"customer_id": 1009, "name": "Iris Patel",      "email": "iris@example.com",     "age": -5,          "purchase_amount": 55.00,   "signup_date": "2023-09-10"},
    # row 10 — null email
    {"customer_id": 1010, "name": "Jake Wilson",     "email": None,                   "age": 41,          "purchase_amount": 180.00,  "signup_date": "2023-10-05"},
    # row 11 — clean
    {"customer_id": 1011, "name": "Karen Zhang",     "email": "karen@example.com",    "age": 36,          "purchase_amount": 95.00,   "signup_date": "2023-11-18"},
    # row 12 — currency symbol in numeric field
    {"customer_id": 1012, "name": "Leo Martinez",    "email": "leo@example.com",      "age": 29,          "purchase_amount": "$149.99","signup_date": "2023-12-01"},
    # row 13 — future date (impossible)
    {"customer_id": 1013, "name": "Mia Thompson",    "email": "mia@example.com",      "age": 33,          "purchase_amount": 220.00,  "signup_date": "2099-01-01"},
    # row 14 — whitespace only name
    {"customer_id": 1014, "name": "   ",             "email": "nina@example.com",     "age": 28,          "purchase_amount": 310.00,  "signup_date": "2023-12-10"},
    # row 15 — clean
    {"customer_id": 1015, "name": "Omar Hassan",     "email": "omar@example.com",     "age": 44,          "purchase_amount": 175.00,  "signup_date": "2023-12-15"},
    # row 16 — negative purchase amount
    {"customer_id": 1016, "name": "Priya Singh",     "email": "priya@example.com",    "age": 31,          "purchase_amount": -50.00,  "signup_date": "2023-12-18"},
    # row 17 — duplicate of row 8
    {"customer_id": 1008, "name": "Henry Kim",       "email": "henry@example.com",    "age": 52,          "purchase_amount": 410.00,  "signup_date": "2023-08-22"},
    # row 18 — null age
    {"customer_id": 1018, "name": "Rachel Green",    "email": "rachel@example.com",   "age": None,        "purchase_amount": 88.00,   "signup_date": "2023-12-20"},
    # row 19 — clean
    {"customer_id": 1019, "name": "Sam Wilson",      "email": "sam@example.com",      "age": 39,          "purchase_amount": 265.00,  "signup_date": "2023-12-22"},
]

CUSTOMER_GROUND_TRUTH = {
    (1,  "purchase_amount"): "flag_null",
    (2,  "age"):             "flag_type_error",
    (3,  "customer_id"):     "flag_duplicate",
    (4,  "purchase_amount"): "flag_outlier",
    (5,  "email"):           "flag_format_error",
    (6,  "name"):            "flag_null",
    (7,  "signup_date"):     "flag_format_error",
    (9,  "age"):             "flag_outlier",
    (10, "email"):           "flag_null",
    (12, "purchase_amount"): "flag_type_error",
    (13, "signup_date"):     "flag_outlier",
    (14, "name"):            "flag_format_error",
    (16, "purchase_amount"): "flag_outlier",
    (17, "customer_id"):     "flag_duplicate",
    (18, "age"):             "flag_null",
}

CUSTOMER_FIX_TRUTH = {
    (1,  "purchase_amount"): "fix_impute_mean",
    (2,  "age"):             "fix_impute_mode",
    (3,  "customer_id"):     "fix_remove_duplicate",
    (4,  "purchase_amount"): "fix_clip_outlier",
    (5,  "email"):           "fix_standardize_format",
    (6,  "name"):            "fix_impute_mode",
    (7,  "signup_date"):     "fix_standardize_format",
    (9,  "age"):             "fix_clip_outlier",
    (10, "email"):           "fix_impute_mode",
    (12, "purchase_amount"): "fix_standardize_format",
    (13, "signup_date"):     "fix_clip_outlier",
    (14, "name"):            "fix_standardize_format",
    (16, "purchase_amount"): "fix_clip_outlier",
    (17, "customer_id"):     "fix_remove_duplicate",
    (18, "age"):             "fix_impute_mean",
}

CUSTOMER_COLUMNS = {
    "customer_id":      "integer",
    "name":             "string",
    "email":            "email",
    "age":              "integer",
    "purchase_amount":  "float",
    "signup_date":      "date",
}

# ─────────────────────────────────────────────────────────────
# DATASET 2 — Employee Records (for Task 3 hard mode)
# ─────────────────────────────────────────────────────────────

EMPLOYEE_DATASET = [
    # row 0 — clean
    {"emp_id": 2001, "full_name": "John Doe",       "department": "Engineering", "salary": 85000, "phone": "+1-555-0101", "join_date": "2020-01-15"},
    # row 1 — null salary
    {"emp_id": 2002, "full_name": "Jane Smith",     "department": "Marketing",   "salary": None,  "phone": "+1-555-0102", "join_date": "2020-03-20"},
    # row 2 — bad phone format
    {"emp_id": 2003, "full_name": "Bob Johnson",    "department": "Sales",       "salary": 62000, "phone": "not-a-phone", "join_date": "2020-05-10"},
    # row 3 — outlier salary
    {"emp_id": 2004, "full_name": "Alice Brown",    "department": "HR",          "salary": 9999999,"phone": "+1-555-0104","join_date": "2020-07-01"},
    # row 4 — duplicate
    {"emp_id": 2001, "full_name": "John Doe",       "department": "Engineering", "salary": 85000, "phone": "+1-555-0101", "join_date": "2020-01-15"},
    # row 5 — clean
    {"emp_id": 2005, "full_name": "Charlie Wilson", "department": "Finance",     "salary": 78000, "phone": "+1-555-0105", "join_date": "2021-01-10"},
    # row 6 — null department
    {"emp_id": 2006, "full_name": "Diana Prince",   "department": None,          "salary": 71000, "phone": "+1-555-0106", "join_date": "2021-03-15"},
    # row 7 — bad date
    {"emp_id": 2007, "full_name": "Eve Taylor",     "department": "Engineering", "salary": 91000, "phone": "+1-555-0107", "join_date": "10-2021-05"},
    # row 8 — clean
    {"emp_id": 2008, "full_name": "Frank Miller",   "department": "Sales",       "salary": 58000, "phone": "+1-555-0108", "join_date": "2021-08-20"},
    # row 9 — negative salary
    {"emp_id": 2009, "full_name": "Grace Lee",      "department": "Marketing",   "salary": -5000, "phone": "+1-555-0109", "join_date": "2021-10-01"},
]

EMPLOYEE_GROUND_TRUTH = {
    (1, "salary"):     "flag_null",
    (2, "phone"):      "flag_format_error",
    (3, "salary"):     "flag_outlier",
    (4, "emp_id"):     "flag_duplicate",
    (6, "department"): "flag_null",
    (7, "join_date"):  "flag_format_error",
    (9, "salary"):     "flag_outlier",
}

EMPLOYEE_FIX_TRUTH = {
    (1, "salary"):     "fix_impute_mean",
    (2, "phone"):      "fix_standardize_format",
    (3, "salary"):     "fix_clip_outlier",
    (4, "emp_id"):     "fix_remove_duplicate",
    (6, "department"): "fix_impute_mode",
    (7, "join_date"):  "fix_standardize_format",
    (9, "salary"):     "fix_clip_outlier",
}

EMPLOYEE_COLUMNS = {
    "emp_id":     "integer",
    "full_name":  "string",
    "department": "string",
    "salary":     "integer",
    "phone":      "string",
    "join_date":  "date",
}

# ─────────────────────────────────────────────────────────────
# CELL BUILDER
# ─────────────────────────────────────────────────────────────

def _build_cells(task_id: int):
    cells = []

    if task_id == 1:
        # Easy — first 4 rows, customer dataset, key columns only
        rows = CUSTOMER_DATASET[:4]
        cols = ["purchase_amount", "age", "email", "name"]
        gt   = CUSTOMER_GROUND_TRUTH
        for row_idx, row in enumerate(rows):
            for col in cols:
                if col not in row: continue
                issue = gt.get((row_idx, col))
                cells.append(DataCell(
                    column=col, row_index=row_idx,
                    value=row[col], expected_type=CUSTOMER_COLUMNS[col],
                    issue_type=issue
                ))

    elif task_id == 2:
        # Medium — first 8 rows, customer dataset, all columns
        rows = CUSTOMER_DATASET[:8]
        cols = list(CUSTOMER_COLUMNS.keys())
        gt   = CUSTOMER_GROUND_TRUTH
        for row_idx, row in enumerate(rows):
            for col in cols:
                if col not in row: continue
                issue = gt.get((row_idx, col))
                cells.append(DataCell(
                    column=col, row_index=row_idx,
                    value=row[col], expected_type=CUSTOMER_COLUMNS[col],
                    issue_type=issue
                ))

    elif task_id == 3:
        # Hard — full customer dataset (20 rows) + employee dataset (10 rows)
        # Customer rows
        for row_idx, row in enumerate(CUSTOMER_DATASET):
            for col, dtype in CUSTOMER_COLUMNS.items():
                if col not in row: continue
                issue = CUSTOMER_GROUND_TRUTH.get((row_idx, col))
                cells.append(DataCell(
                    column=col, row_index=row_idx,
                    value=row[col], expected_type=dtype,
                    issue_type=issue
                ))
        # Employee rows (offset row_index by 100 to distinguish)
        for row_idx, row in enumerate(EMPLOYEE_DATASET):
            for col, dtype in EMPLOYEE_COLUMNS.items():
                if col not in row: continue
                issue = EMPLOYEE_GROUND_TRUTH.get((row_idx, col))
                cells.append(DataCell(
                    column=col, row_index=row_idx + 100,
                    value=row[col], expected_type=dtype,
                    issue_type=issue
                ))
        random.shuffle(cells)

    return cells


# ─────────────────────────────────────────────────────────────
# MAIN ENVIRONMENT CLASS
# ─────────────────────────────────────────────────────────────

class DataGuardianEnv:
    def __init__(self, task_id: int = 1):
        assert task_id in (1, 2, 3), "task_id must be 1, 2, or 3"
        self.task_id = task_id
        self._cells = []
        self._step = 0
        self._issues_found = 0
        self._issues_fixed = 0
        self._false_positives = 0
        self._done = False
        self._total_reward = 0.0

    def reset(self) -> Observation:
        self._cells = _build_cells(self.task_id)
        self._step = 0
        self._issues_found = 0
        self._issues_fixed = 0
        self._false_positives = 0
        self._done = False
        self._total_reward = 0.0
        return self._make_obs()

    def step(self, action: Action) -> tuple:
        if self._done:
            raise RuntimeError("Episode done — call reset() first.")
        cell = self._cells[self._step]
        reward, correct = self._score_action(cell, action)
        self._total_reward += reward.value

        if action.decision.startswith("flag_") and reward.value >= 0.8:
            self._issues_found += 1
        if action.decision.startswith("fix_") and reward.value >= 0.8:
            self._issues_fixed += 1
        if reward.value <= 0.2 and cell.issue_type is None:
            self._false_positives += 1

        self._step += 1
        self._done = self._step >= len(self._cells)
        return self._make_obs(), reward, self._done, {
            "total_reward":    round(self._total_reward, 4),
            "issues_found":    self._issues_found,
            "issues_fixed":    self._issues_fixed,
            "false_positives": self._false_positives,
        }

    def state(self) -> dict:
        total = len(self._cells)
        total_issues = sum(1 for c in self._cells if c.issue_type)
        return {
            "task_id":          self.task_id,
            "step":             self._step,
            "total_steps":      total,
            "issues_found":     self._issues_found,
            "issues_fixed":     self._issues_fixed,
            "false_positives":  self._false_positives,
            "total_reward":     round(self._total_reward, 4),
            "accuracy":         round(self._issues_found / max(1, total_issues), 4),
            "false_positive_rate": round(self._false_positives / max(1, self._step), 4),
            "done":             self._done,
        }

    def _make_obs(self) -> Observation:
        idx  = min(self._step, len(self._cells) - 1)
        cell = self._cells[idx]
        total = len(self._cells)
        return Observation(
            current_cell=cell,
            dataset_name="customer_orders_2023" if cell.row_index < 100 else "employee_records_2023",
            total_rows=len(CUSTOMER_DATASET) + len(EMPLOYEE_DATASET),
            total_columns=max(len(CUSTOMER_COLUMNS), len(EMPLOYEE_COLUMNS)),
            issues_found_so_far=self._issues_found,
            issues_fixed_so_far=self._issues_fixed,
            false_positives_so_far=self._false_positives,
            step_number=self._step,
            progress=max(0.0001, min(0.9999, round(self._step / total, 4))) if total else 0.9999,
        )

    def _score_action(self, cell: DataCell, action: Action):
        key = (cell.row_index, cell.column)
        # Choose correct ground truth based on dataset
        if cell.row_index >= 100:
            adj_key = (cell.row_index - 100, cell.column)
            gt_flag = EMPLOYEE_GROUND_TRUTH.get(adj_key)
            gt_fix  = EMPLOYEE_FIX_TRUTH.get(adj_key)
        else:
            gt_flag = CUSTOMER_GROUND_TRUTH.get(key)
            gt_fix  = CUSTOMER_FIX_TRUTH.get(key)

        is_issue = gt_flag is not None
        dec = action.decision

        if self.task_id == 1:
            if not is_issue:
                if dec == "mark_clean":
                    return Reward(value=0.83, reason="Correct — cell is clean.", correct_action="mark_clean"), "mark_clean"
                return Reward(value=0.17, reason=f"False positive — cell is clean but flagged as {dec}.", correct_action="mark_clean"), "mark_clean"
            else:
                if dec == gt_flag:
                    return Reward(value=0.83, reason=f"Perfect detection: {dec}.", correct_action=gt_flag), gt_flag
                elif dec.startswith("flag_"):
                    return Reward(value=0.37, reason=f"Issue detected but wrong type. Expected {gt_flag}.", correct_action=gt_flag), gt_flag
                return Reward(value=0.17, reason=f"Missed issue. Expected {gt_flag}.", correct_action=gt_flag), gt_flag

        elif self.task_id == 2:
            if not is_issue:
                if dec == "mark_clean":
                    return Reward(value=0.83, reason="Correct — cell is clean.", correct_action="mark_clean"), "mark_clean"
                return Reward(value=0.17, reason="False positive fix on clean cell.", correct_action="mark_clean"), "mark_clean"
            else:
                if dec == gt_fix:
                    return Reward(value=0.83, reason=f"Perfect fix: {dec}.", correct_action=gt_fix), gt_fix
                elif dec.startswith("fix_"):
                    return Reward(value=0.43, reason=f"Fix applied but not optimal. Expected {gt_fix}.", correct_action=gt_fix), gt_fix
                elif dec == gt_flag:
                    return Reward(value=0.51, reason="Correct detection but Task 2 requires fixing.", correct_action=gt_fix), gt_fix
                return Reward(value=0.17, reason=f"Wrong action. Expected {gt_fix}.", correct_action=gt_fix), gt_fix

        else:  # Task 3
            if not is_issue:
                if dec == "mark_clean":
                    return Reward(value=0.83, reason="Correct — cell is clean.", correct_action="mark_clean"), "mark_clean"
                return Reward(value=0.17, reason="False positive on clean cell.", correct_action="mark_clean"), "mark_clean"
            else:
                if dec == gt_fix:
                    return Reward(value=0.83, reason=f"Full pipeline correct: {dec}.", correct_action=gt_fix), gt_fix
                elif dec == gt_flag:
                    return Reward(value=0.59, reason="Correct detection but Task 3 requires fix too.", correct_action=gt_fix), gt_fix
                elif dec.startswith("fix_"):
                    return Reward(value=0.37, reason=f"Fix applied but wrong strategy. Best: {gt_fix}.", correct_action=gt_fix), gt_fix
                return Reward(value=0.17, reason=f"Missed. Expected {gt_fix}.", correct_action=gt_fix), gt_fix
