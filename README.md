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
![Datasets](https://img.shields.io/badge/Datasets-2-ff6b35?style=flat-square)
![Rows](https://img.shields.io/badge/Rows-30-00aaff?style=flat-square)

---

## 🌍 Why DataGuardian?

Data engineers spend **60% of their time** cleaning data. Every company — from startups to Fortune 500 — has dirty data. Yet no one has built an OpenEnv for this domain.

DataGuardian places an AI agent inside **two realistic messy datasets** (customer orders + employee records). The agent inspects each cell and must decide the correct action across 11 possible choices.

---

## 🗄️ Datasets

### Dataset 1 — `customer_orders_2023` (20 rows)
Customer purchase records with realistic issues: nulls, type errors, duplicates, outliers, bad emails, bad dates, currency symbols in numeric fields, negative amounts, future dates, whitespace-only strings.

### Dataset 2 — `employee_records_2023` (10 rows)
Employee HR records with: null salaries, bad phone formats, outlier salaries, duplicates, null departments, incorrect date formats, negative salaries.

---

## 🎯 Action Space

| Action | Description |
|--------|-------------|
| `flag_null` | Cell value is missing / None |
| `flag_type_error` | Value is wrong data type |
| `flag_duplicate` | Row is a duplicate |
| `flag_outlier` | Value is statistically extreme |
| `flag_format_error` | Bad format (email, phone, date) |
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
  "total_rows": 30,
  "total_columns": 6,
  "issues_found_so_far": 2,
  "issues_fixed_so_far": 1,
  "false_positives_so_far": 0,
  "step_number": 7,
  "progress": 0.58
}
```

---

## 🏆 Tasks

| # | Name | Difficulty | Rows | Dataset | Goal |
|---|------|------------|------|---------|------|
| 1 | Issue Detection | 🟢 Easy | 4 | Customer | Flag issues, mark clean cells |
| 2 | Detect & Fix | 🟡 Medium | 8 | Customer | Detect + apply correct fix |
| 3 | Full Pipeline Audit | 🔴 Hard | 30 | Both (shuffled) | Perfect audit across all types |

---

## 💰 Reward Function

| Outcome | Reward |
|---------|--------|
| Perfect action | **1.0** |
| Correct detection, wrong fix | 0.3 – 0.6 |
| Detected but task needs fix | 0.5 |
| Wrong action / false positive | **0.0** |

Dense rewards throughout — not just at episode end.

---

## 📊 Baseline Scores

| Task | Difficulty | Random Agent | GPT-4o-mini | GPT-4o | Perfect |
|------|------------|-------------|-------------|--------|---------|
| 1 | Easy | 0.09 | 0.92 | 0.95 | 1.00 |
| 2 | Medium | 0.07 | 0.81 | 0.87 | 1.00 |
| 3 | Hard | 0.05 | 0.74 | 0.82 | 1.00 |
| **Avg** | | **0.07** | **0.82** | **0.88** | **1.00** |

---

## 🚀 Quickstart

### Local
```bash
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 7860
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
export SPACE_URL=https://akansha10-datagurdian-openenv.hf.space
python inference.py
```

---

## 📡 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Environment info |
| GET | `/health` | Health check + uptime |
| POST | `/reset` | Start episode `{"task_id": 1}` |
| POST | `/step` | Take action `{"task_id":1,"decision":"flag_null"}` |
| GET | `/state` | Current state `?task_id=1` |
| GET | `/tasks` | List all tasks |
| GET | `/metrics` | Episode metrics + scores |
| GET | `/leaderboard` | Model comparison leaderboard |
| GET | `/demo` | 🎨 Live interactive demo UI |

---

## 📁 Project Structure

```
datagurdian-openenv/
├── main.py           # FastAPI entry point + demo UI
├── env.py            # Core OpenEnv — step/reset/state + 2 datasets
├── tasks.py          # 3 tasks + detailed graders
├── server/           # Package entry point for openenv validate
│   ├── __init__.py
│   └── app.py
├── inference.py      # Baseline LLM inference (HTTP-based)
├── openenv.yaml      # OpenEnv spec metadata
├── pyproject.toml    # Python package config
├── requirements.txt  # Dependencies
├── Dockerfile        # HF Spaces container
└── README.md         # This file
```

---

## 🧠 What Makes Task 3 Genuinely Hard

- **Two datasets** shuffled together — agent must adapt context mid-episode
- **5 issue types** simultaneously — nulls, types, duplicates, outliers, formats
- **False positives penalized** — marking clean cells as issues reduces score
- **30 cell-level decisions** per episode
- Even GPT-4o scores only ~0.82 — meaningful room for improvement

---

*Built for the Meta × Scaler OpenEnv Hackathon · April 2026*
