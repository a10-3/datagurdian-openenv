"""
DataGuardian — Pydantic Models
Action, Observation, and State definitions following OpenEnv spec.
"""

from pydantic import BaseModel
from typing import Literal, Optional, Any, Dict
import uuid


class DataGuardianAction(BaseModel):
    """Action the agent takes on a data cell."""
    decision: Literal[
        "flag_null", "flag_type_error", "flag_duplicate",
        "flag_outlier", "flag_format_error",
        "fix_impute_mean", "fix_impute_mode",
        "fix_standardize_format", "fix_remove_duplicate",
        "fix_clip_outlier", "mark_clean",
    ]
    confidence: float = 0.9


class DataCell(BaseModel):
    """A single cell in the dataset being inspected."""
    column: str
    row_index: int
    value: Any
    expected_type: str
    issue_type: Optional[str] = None


class DataGuardianObservation(BaseModel):
    """Observation returned after each step."""
    done: bool = False
    reward: Optional[float] = None
    current_cell: DataCell
    dataset_name: str
    total_rows: int
    total_columns: int
    issues_found_so_far: int
    issues_fixed_so_far: int
    false_positives_so_far: int
    step_number: int
    progress: float
    metadata: Dict[str, Any] = {}


class DataGuardianState(BaseModel):
    """Current state of the environment."""
    episode_id: str = ""
    task_id: int = 1
    step: int = 0
    total_steps: int = 0
    issues_found: int = 0
    issues_fixed: int = 0
    false_positives: int = 0
    total_reward: float = 0.0
    accuracy: float = 0.0
    false_positive_rate: float = 0.0
    done: bool = False
    step_count: int = 0
