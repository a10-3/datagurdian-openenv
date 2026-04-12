"""
DataGuardian — Core Environment
Scores strictly between 0 and 1 (not 0.0 or 1.0) per spec.
"""

import uuid
import random
from typing import Optional

try:
    from openenv.core.env_server import Environment
    OPENENV_AVAILABLE = True
except ImportError:
    OPENENV_AVAILABLE = False
    class Environment:
        def __init__(self): pass

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import (
    DataGuardianAction, DataGuardianObservation,
    DataGuardianState, DataCell
)

# ── Reward constants — strictly between 0 and 1 ───────────────
REWARD_PERFECT      = 0.83   # correct action (not 1.0)
REWARD_CLOSE_FLAG   = 0.37   # right category wrong type
REWARD_DETECTED     = 0.51   # detected but needs fix
REWARD_WRONG_FIX    = 0.43   # fix but wrong strategy
REWARD_WRONG        = 0.17   # completely wrong (not 0.0)
REWARD_CLEAN        = 0.83   # correctly marked clean (not 1.0)
REWARD_FALSE_POS    = 0.17   # false positive (not 0.0)

# ─────────────────────────────────────────────────────────────
# DATASET 1 — Customer Orders (20 rows)
# ─────────────────────────────────────────────────────────────
CUSTOMER_DATASET = [
    {"customer_id": 1001, "name": "Alice Johnson",  "email": "alice@example.com",  "age": 29,           "purchase_amount": 149.99,  "signup_date": "2023-01-15"},
    {"customer_id": 1002, "name": "Bob Smith",      "email": "bob@example.com",    "age": 34,           "purchase_amount": None,    "signup_date": "2023-02-10"},
    {"customer_id": 1003, "name": "Carol White",    "email": "carol@example.com",  "age": "twenty-five","purchase_amount": 89.50,   "signup_date": "2023-03-05"},
    {"customer_id": 1001, "name": "Alice Johnson",  "email": "alice@example.com",  "age": 29,           "purchase_amount": 149.99,  "signup_date": "2023-01-15"},
    {"customer_id": 1004, "name": "Dave Brown",     "email": "dave@example.com",   "age": 45,           "purchase_amount": 999999,  "signup_date": "2023-04-20"},
    {"customer_id": 1005, "name": "Eve Davis",      "email": "eve-not-an-email",   "age": 31,           "purchase_amount": 200.00,  "signup_date": "2023-05-01"},
    {"customer_id": 1006, "name": None,             "email": "frank@example.com",  "age": 27,           "purchase_amount": 75.00,   "signup_date": "2023-06-15"},
    {"customer_id": 1007, "name": "Grace Lee",      "email": "grace@example.com",  "age": 38,           "purchase_amount": 320.00,  "signup_date": "15/07/2023"},
    {"customer_id": 1008, "name": "Henry Kim",      "email": "henry@example.com",  "age": 52,           "purchase_amount": 410.00,  "signup_date": "2023-08-22"},
    {"customer_id": 1009, "name": "Iris Patel",     "email": "iris@example.com",   "age": -5,           "purchase_amount": 55.00,   "signup_date": "2023-09-10"},
    {"customer_id": 1010, "name": "Jake Wilson",    "email": None,                 "age": 41,           "purchase_amount": 180.00,  "signup_date": "2023-10-05"},
    {"customer_id": 1011, "name": "Karen Zhang",    "email": "karen@example.com",  "age": 36,           "purchase_amount": 95.00,   "signup_date": "2023-11-18"},
    {"customer_id": 1012, "name": "Leo Martinez",   "email": "leo@example.com",    "age": 29,           "purchase_amount": "$149",   "signup_date": "2023-12-01"},
    {"customer_id": 1013, "name": "Mia Thompson",   "email": "mia@example.com",    "age": 33,           "purchase_amount": 220.00,  "signup_date": "2099-01-01"},
    {"customer_id": 1014, "name": "   ",            "email": "nina@example.com",   "age": 28,           "purchase_amount": 310.00,  "signup_date": "2023-12-10"},
    {"customer_id": 1015, "name": "Omar Hassan",    "email": "omar@example.com",   "age": 44,           "purchase_amount": 175.00,  "signup_date": "2023-12-15"},
    {"customer_id": 1016, "name": "Priya Singh",    "email": "priya@example.com",  "age": 31,           "purchase_amount": -50.00,  "signup_date": "2023-12-18"},
    {"customer_id": 1008, "name": "Henry Kim",      "email": "henry@example.com",  "age": 52,           "purchase_amount": 410.00,  "signup_date": "2023-08-22"},
    {"customer_id": 1018, "name": "Rachel Green",   "email": "rachel@example.com", "age": None,         "purchase_amount": 88.00,   "signup_date": "2023-12-20"},
    {"customer_id": 1019, "name": "Sam Wilson",     "email": "sam@example.com",    "age": 39,           "purchase_amount": 265.00,  "signup_date": "2023-12-22"},
]

CUSTOMER_FLAG_TRUTH = {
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
    "customer_id": "integer", "name": "string",
    "email": "email", "age": "integer",
    "purchase_amount": "float", "signup_date": "date",
}

# ─────────────────────────────────────────────────────────────
# DATASET 2 — Employee Records (10 rows)
# ─────────────────────────────────────────────────────────────
EMPLOYEE_DATASET = [
    {"emp_id": 2001, "full_name": "John Doe",       "department": "Engineering", "salary": 85000, "phone": "+1-555-0101", "join_date": "2020-01-15"},
    {"emp_id": 2002, "full_name": "Jane Smith",     "department": "Marketing",   "salary": None,  "phone": "+1-555-0102", "join_date": "2020-03-20"},
    {"emp_id": 2003, "full_name": "Bob Johnson",    "department": "Sales",       "salary": 62000, "phone": "not-a-phone", "join_date": "2020-05-10"},
    {"emp_id": 2004, "full_name": "Alice Brown",    "department": "HR",          "salary": 9999999,"phone": "+1-555-0104","join_date": "2020-07-01"},
    {"emp_id": 2001, "full_name": "John Doe",       "department": "Engineering", "salary": 85000, "phone": "+1-555-0101", "join_date": "2020-01-15"},
    {"emp_id": 2005, "full_name": "Charlie Wilson", "department": "Finance",     "salary": 78000, "phone": "+1-555-0105", "join_date": "2021-01-10"},
    {"emp_id": 2006, "full_name": "Diana Prince",   "department": None,          "salary": 71000, "phone": "+1-555-0106", "join_date": "2021-03-15"},
    {"emp_id": 2007, "full_name": "Eve Taylor",     "department": "Engineering", "salary": 91000, "phone": "+1-555-0107", "join_date": "10-2021-05"},
    {"emp_id": 2008, "full_name": "Frank Miller",   "department": "Sales",       "salary": 58000, "phone": "+1-555-0108", "join_date": "2021-08-20"},
    {"emp_id": 2009, "full_name": "Grace Lee",      "department": "Marketing",   "salary": -5000, "phone": "+1-555-0109", "join_date": "2021-10-01"},
]

EMPLOYEE_FLAG_TRUTH = {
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
    "emp_id": "integer", "full_name": "string",
    "department": "string", "salary": "integer",
    "phone": "string", "join_date": "date",
}


def _build_cells(task_id: int):
    cells = []
    if task_id == 1:
        for ri, row in enumerate(CUSTOMER_DATASET[:4]):
            for col in ["purchase_amount", "age", "email", "name"]:
                cells.append(DataCell(
                    column=col, row_index=ri,
                    value=row.get(col),
                    expected_type=CUSTOMER_COLUMNS[col],
                    issue_type=CUSTOMER_FLAG_TRUTH.get((ri, col))
                ))
    elif task_id == 2:
        for ri, row in enumerate(CUSTOMER_DATASET[:8]):
            for col, dtype in CUSTOMER_COLUMNS.items():
                cells.append(DataCell(
                    column=col, row_index=ri,
                    value=row.get(col),
                    expected_type=dtype,
                    issue_type=CUSTOMER_FLAG_TRUTH.get((ri, col))
                ))
    else:
        for ri, row in enumerate(CUSTOMER_DATASET):
            for col, dtype in CUSTOMER_COLUMNS.items():
                cells.append(DataCell(
                    column=col, row_index=ri,
                    value=row.get(col),
                    expected_type=dtype,
                    issue_type=CUSTOMER_FLAG_TRUTH.get((ri, col))
                ))
        for ri, row in enumerate(EMPLOYEE_DATASET):
            for col, dtype in EMPLOYEE_COLUMNS.items():
                cells.append(DataCell(
                    column=col, row_index=ri + 100,
                    value=row.get(col),
                    expected_type=dtype,
                    issue_type=EMPLOYEE_FLAG_TRUTH.get((ri, col))
                ))
        random.shuffle(cells)
    return cells


class DataGuardianEnvironment(Environment):
    """DataGuardian OpenEnv — Data Quality Checking Environment."""

    def __init__(self):
        if OPENENV_AVAILABLE:
            super().__init__()
        self._state = DataGuardianState()
        self._cells = []
        self._step = 0
        self._issues_found = 0
        self._issues_fixed = 0
        self._false_positives = 0
        self._total_reward = 0.0
        self._done = False
        self._task_id = 1

    def reset(self, task_id: int = 1) -> DataGuardianObservation:
        self._task_id = task_id
        self._cells = _build_cells(task_id)
        self._step = 0
        self._issues_found = 0
        self._issues_fixed = 0
        self._false_positives = 0
        self._total_reward = 0.0
        self._done = False
        self._state = DataGuardianState(
            episode_id=str(uuid.uuid4()),
            task_id=task_id,
            total_steps=len(self._cells),
        )
        return self._make_obs()

    def step(self, action: DataGuardianAction) -> DataGuardianObservation:
        if self._done:
            raise RuntimeError("Episode done. Call reset() first.")
        cell = self._cells[self._step]
        reward = self._score(cell, action)
        self._total_reward += reward

        if action.decision.startswith("flag_") and reward >= 0.8:
            self._issues_found += 1
        if action.decision.startswith("fix_") and reward >= 0.8:
            self._issues_fixed += 1
        if reward <= 0.1 and cell.issue_type is None:
            self._false_positives += 1

        self._step += 1
        self._done = self._step >= len(self._cells)
        self._state.step = self._step
        self._state.step_count = self._step
        self._state.total_reward = round(self._total_reward, 4)
        self._state.done = self._done

        obs = self._make_obs()
        obs.reward = reward
        obs.done = self._done
        return obs

    @property
    def state(self) -> DataGuardianState:
        total_issues = sum(1 for c in self._cells if c.issue_type)
        self._state.issues_found = self._issues_found
        self._state.issues_fixed = self._issues_fixed
        self._state.false_positives = self._false_positives
        self._state.accuracy = round(
            self._issues_found / max(1, total_issues), 4)
        self._state.false_positive_rate = round(
            self._false_positives / max(1, self._step), 4)
        return self._state

    def _make_obs(self) -> DataGuardianObservation:
        idx  = min(self._step, len(self._cells) - 1)
        cell = self._cells[idx]
        total = len(self._cells)
        return DataGuardianObservation(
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

    def _score(self, cell: DataCell, action: DataGuardianAction) -> float:
        """
        Score action. Returns float STRICTLY between 0 and 1.
        Never returns exactly 0.0 or 1.0 per hackathon spec.
        """
        if cell.row_index >= 100:
            adj = cell.row_index - 100
            gt_flag = EMPLOYEE_FLAG_TRUTH.get((adj, cell.column))
            gt_fix  = EMPLOYEE_FIX_TRUTH.get((adj, cell.column))
        else:
            gt_flag = CUSTOMER_FLAG_TRUTH.get((cell.row_index, cell.column))
            gt_fix  = CUSTOMER_FIX_TRUTH.get((cell.row_index, cell.column))

        is_issue = gt_flag is not None
        dec = action.decision

        if self._task_id == 1:
            if not is_issue:
                return REWARD_CLEAN if dec == "mark_clean" else REWARD_FALSE_POS
            if dec == gt_flag:           return REWARD_PERFECT
            if dec.startswith("flag_"):  return REWARD_CLOSE_FLAG
            return REWARD_WRONG

        elif self._task_id == 2:
            if not is_issue:
                return REWARD_CLEAN if dec == "mark_clean" else REWARD_FALSE_POS
            if dec == gt_fix:            return REWARD_PERFECT
            if dec.startswith("fix_"):   return REWARD_WRONG_FIX
            if dec == gt_flag:           return REWARD_DETECTED
            return REWARD_WRONG

        else:
            if not is_issue:
                return REWARD_CLEAN if dec == "mark_clean" else REWARD_FALSE_POS
            if dec == gt_fix:            return REWARD_PERFECT
            if dec == gt_flag:           return REWARD_DETECTED
            if dec.startswith("fix_"):   return REWARD_WRONG_FIX
            return REWARD_WRONG
