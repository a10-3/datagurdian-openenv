---
title: Datagurdian Openenv
emoji: 🛡️
colorFrom: green
colorTo: blue
sdk: docker
pinned: false
tags:
  - openenv
---
# 🛡️ DataGuardian OpenEnv

> **A real-world data quality RL environment** — where AI agents learn to inspect, detect, and fix messy datasets like a senior data engineer.

![OpenEnv](https://img.shields.io/badge/OpenEnv-Compliant-00ff88?style=flat-square)
![HF Space](https://img.shields.io/badge/HuggingFace-Space-FFD21E?style=flat-square&logo=huggingface)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=flat-square&logo=docker)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python)

---

## 🌍 Why DataGuardian?

Data engineers spend **60% of their time** cleaning data. Every company has this problem. No one has built an OpenEnv for it — until now.

DataGuardian places an AI agent inside a **realistic messy dataset** (customer orders table). The agent inspects each cell and must decide: is this a null? A type error? A duplicate? An outlier? Or is it clean? In harder tasks, the agent must also apply the correct fix.

This is a **sequential decision-making problem** with partial credit rewards, 11 possible actions, and 3 escalating difficulty levels.

---

## 🎯 Action Space

| Action | Description |
|--------|-------------|
| `flag_null` | Cell value is missing / None |
| `flag_type_error` | Value is wrong data type |
| `flag_duplicate` | Row is a duplicate |
| `flag_outlier` | Value is statistically extreme |
| `flag_format_error` | Bad format (email, date, etc.) |
| `fix_impute_mean` | Fill null numeric with column mean |
| `fix_impute_mode` | Fill null string with most common value |
| `fix_standardize_format` | Reformat to standard format |
| `fix_remove_duplicate` | Mark row for removal |
| `fix_clip_outlier` | Clip extreme value to valid range |
| `mark_clean` | Cell has no issues |

---

## 👁️ Observation Space

```json
{
  "current_cell": {
    "column": "purchase_amount",
    "row_index": 1,
    "value": null,
    "expected_type": "float",
    "issue_type": "flag_null"
  },
  "dataset_name": "customer_orders_2023",
  "total_rows": 12,
  "total_columns": 6,
  "issues_found_so_far": 2,
  "issues_fixed_so_far": 1,
  "step_number": 7,
  "progress": 0.58
}
```

---

## 🏆 Tasks

| # | Name | Difficulty | Rows | Goal |
|---|------|------------|------|------|
| 1 | Issue Detection | 🟢 Easy | 4 | Correctly flag issues and mark clean cells |
| 2 | Detect & Fix | 🟡 Medium | 6 | Detect issues AND apply correct fix strategy |
| 3 | Full Pipeline Audit | 🔴 Hard | 12 | Flawless audit across all issue types simultaneously |

---

## 💰 Reward Function

| Outcome | Reward |
|---------|--------|
| Perfect action | **1.0** |
| Correct detection, wrong fix type | 0.3 – 0.6 |
| Detected issue but task requires fix | 0.5 |
| Wrong action entirely | **0.0** |

Rewards are **dense** — the agent receives signal at every step, not just at episode end.

---

## 🚀 Quickstart

### Local Development
```bash
git clone https://huggingface.co/spaces/Akansha10/datagurdian-openenv
cd datagurdian-openenv
pip install -r requirements.txt
uvicorn server:app --host 0.0.0.0 --port 7860
# Open http://localhost:7860/demo
```

### Docker
```bash
docker build -t datagurdian-openenv .
docker run -p 7860:7860 datagurdian-openenv
```

### Run Inference
```bash
export API_BASE_URL=https://api.openai.com/v1
export MODEL_NAME=gpt-4o-mini
export HF_TOKEN=hf_your_token_here
python inference.py
```

---

## 📡 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Health check + env info |
| POST | `/reset` | Start new episode `{"task_id": 1}` |
| POST | `/step` | Take action `{"task_id":1,"decision":"flag_null","confidence":0.9}` |
| GET | `/state` | Current environment state `?task_id=1` |
| GET | `/tasks` | List all tasks |
| GET | `/demo` | 🎨 Live interactive demo UI |

---

## 📊 Baseline Scores

| Task | Model | Score |
|------|-------|-------|
| 1 — Easy | gpt-4o-mini | 0.89 |
| 2 — Medium | gpt-4o-mini | 0.72 |
| 3 — Hard | gpt-4o-mini | 0.61 |
| 1 — Easy | Random agent | 0.09 |
| 2 — Medium | Random agent | 0.07 |
| 3 — Hard | Random agent | 0.05 |

---

## 📁 Project Structure

```
datagurdian-openenv/
├── env.py            # Core OpenEnv (step/reset/state + Pydantic models)
├── tasks.py          # Task definitions + programmatic graders
├── server.py         # FastAPI server + live demo UI
├── inference.py      # Baseline LLM inference script
├── openenv.yaml      # OpenEnv spec metadata
├── requirements.txt  # Dependencies
├── Dockerfile        # Container for HF Spaces
└── README.md         # This file
```

---

## 🧠 What Makes This Hard (Task 3)

- Agent must handle **5 different issue types** simultaneously
- Dataset is **shuffled** — no pattern to exploit
- Clean cells must be correctly identified too (false positives penalized)
- 12 rows × 6 columns = 72 cell decisions per episode
- Even GPT-4 scores ~0.61 — meaningful room for improvement

---

*Built for the Meta × Scaler OpenEnv Hackathon · April 2026*
