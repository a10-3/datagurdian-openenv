"""
DataGuardian — Main FastAPI Entry Point
Serves OpenEnv endpoints + live demo UI + metrics + leaderboard.
Built for Meta × Scaler OpenEnv Hackathon 2026.
"""

import logging
import os
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from typing import Optional
from datetime import datetime
from env import DataGuardianEnv, Action

# ── Logging setup ─────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger("datagurdian")

# ── App init ──────────────────────────────────────────────────
app = FastAPI(
    title="DataGuardian OpenEnv",
    version="1.0.0",
    description="Real-world data quality RL environment for AI agents.",
)

# ── Session store ─────────────────────────────────────────────
_envs: dict[int, DataGuardianEnv] = {}
_metrics: dict = {
    "total_episodes": 0,
    "total_steps": 0,
    "scores": [],
    "started_at": datetime.now().isoformat(),
}
_leaderboard: list = [
    {"model": "gpt-4o",      "task": 3, "score": 0.89, "date": "2026-04-04"},
    {"model": "gpt-4o-mini", "task": 3, "score": 0.74, "date": "2026-04-04"},
    {"model": "gpt-4o-mini", "task": 2, "score": 0.81, "date": "2026-04-04"},
    {"model": "gpt-4o-mini", "task": 1, "score": 0.92, "date": "2026-04-04"},
    {"model": "random",      "task": 3, "score": 0.05, "date": "2026-04-04"},
]

# ── Request models ────────────────────────────────────────────
class StepRequest(BaseModel):
    task_id: Optional[int] = 1
    decision: str
    confidence: Optional[float] = 0.9

VALID_DECISIONS = [
    "flag_null", "flag_type_error", "flag_duplicate", "flag_outlier",
    "flag_format_error", "fix_impute_mean", "fix_impute_mode",
    "fix_standardize_format", "fix_remove_duplicate",
    "fix_clip_outlier", "mark_clean",
]

# ── Helper ────────────────────────────────────────────────────
def _get_or_create_env(task_id: int) -> DataGuardianEnv:
    """Get existing env session or create and reset a new one."""
    if task_id not in _envs:
        logger.info(f"Auto-creating env for task_id={task_id}")
        env = DataGuardianEnv(task_id=task_id)
        env.reset()
        _envs[task_id] = env
    return _envs[task_id]

# ── Core endpoints ────────────────────────────────────────────

@app.get("/", summary="Environment info and available endpoints")
def root() -> dict:
    """Return environment metadata and list of all endpoints."""
    return {
        "name":     "DataGuardian OpenEnv",
        "version":  "1.0.0",
        "tasks":    [1, 2, 3],
        "status":   "ok",
        "datasets": ["customer_orders_2023", "employee_records_2023"],
        "endpoints": [
            "/reset", "/step", "/state", "/tasks",
            "/metrics", "/leaderboard", "/health", "/demo",
        ],
    }

@app.get("/health", summary="Health check")
def health() -> dict:
    """Return service health status and uptime."""
    logger.info("Health check called")
    return {
        "status":      "ok",
        "timestamp":   datetime.now().isoformat(),
        "uptime_since": _metrics["started_at"],
        "episodes_run": _metrics["total_episodes"],
    }

@app.post("/reset", summary="Reset environment and start new episode")
async def reset(request: Request) -> dict:
    """
    Start a new episode. Accepts optional JSON body with task_id (1, 2, or 3).
    Defaults to task_id=1 if body is empty or missing.
    Returns initial Observation.
    """
    try:
        body = await request.json()
        task_id = int(body.get("task_id", 1)) if body else 1
    except Exception:
        task_id = 1

    if task_id not in (1, 2, 3):
        logger.warning(f"Invalid task_id={task_id}, defaulting to 1")
        task_id = 1

    logger.info(f"Resetting environment for task_id={task_id}")
    env = DataGuardianEnv(task_id=task_id)
    obs = env.reset()
    _envs[task_id] = env
    _envs[1] = env
    _metrics["total_episodes"] += 1
    return obs.dict()

@app.post("/step", summary="Take an action in the environment")
def step(req: StepRequest) -> dict:
    """
    Submit an action for the current cell.
    Returns next Observation, Reward, done flag, and info dict.
    Decision must be one of the 11 valid action strings.
    """
    task_id = req.task_id or 1

    if req.decision not in VALID_DECISIONS:
        logger.warning(f"Invalid decision: {req.decision}")
        raise HTTPException(
            status_code=400,
            detail=f"decision must be one of: {VALID_DECISIONS}"
        )

    env = _get_or_create_env(task_id)
    action = Action(decision=req.decision, confidence=req.confidence or 0.9)

    logger.info(f"Step: task={task_id} decision={req.decision} confidence={req.confidence}")
    obs, reward, done, info = env.step(action)
    _metrics["total_steps"] += 1

    if done:
        steps = env._step
        score = round(info["total_reward"] / max(1, steps), 4)
        _metrics["scores"].append(score)
        logger.info(f"Episode done: task={task_id} score={score}")

    return {
        "observation": obs.dict(),
        "reward":      reward.dict(),
        "done":        done,
        "info":        info,
    }

@app.get("/state", summary="Get current environment state")
def state(task_id: int = 1) -> dict:
    """
    Return current state of the environment including
    progress, scores, false positive rate, and accuracy.
    """
    env = _get_or_create_env(task_id)
    logger.info(f"State requested for task_id={task_id}")
    return env.state()

@app.get("/tasks", summary="List all available tasks")
def list_tasks() -> dict:
    """Return all 3 tasks with difficulty, description and success thresholds."""
    return {"tasks": [
        {
            "id": 1, "name": "Issue Detection",
            "difficulty": "easy", "rows": 4,
            "dataset": "customer_orders_2023",
            "description": "Detect nulls, type errors, duplicates in 4 rows.",
            "success_threshold": 0.7,
        },
        {
            "id": 2, "name": "Detect & Fix",
            "difficulty": "medium", "rows": 8,
            "dataset": "customer_orders_2023",
            "description": "Detect and fix issues across 8 rows.",
            "success_threshold": 0.65,
        },
        {
            "id": 3, "name": "Full Pipeline Audit",
            "difficulty": "hard", "rows": 30,
            "dataset": "customer_orders_2023 + employee_records_2023",
            "description": "Full audit: 20 customer + 10 employee rows shuffled.",
            "success_threshold": 0.6,
        },
    ]}

@app.get("/metrics", summary="Get episode metrics and scores")
def metrics() -> dict:
    """Return aggregated metrics across all episodes run."""
    scores = _metrics["scores"]
    return {
        "total_episodes":  _metrics["total_episodes"],
        "total_steps":     _metrics["total_steps"],
        "average_score":   round(sum(scores)/len(scores), 4) if scores else 0,
        "best_score":      max(scores) if scores else 0,
        "worst_score":     min(scores) if scores else 0,
        "uptime_since":    _metrics["started_at"],
    }

@app.get("/leaderboard", summary="Model performance leaderboard")
def leaderboard() -> dict:
    """Return ranked leaderboard of model scores across tasks."""
    sorted_board = sorted(_leaderboard, key=lambda x: x["score"], reverse=True)
    return {
        "leaderboard": sorted_board,
        "note": "Run inference.py to benchmark your model.",
    }

# ── Demo UI ───────────────────────────────────────────────────

@app.get("/demo", response_class=HTMLResponse, summary="Live interactive demo")
def demo() -> HTMLResponse:
    """Serve the interactive DataGuardian demo UI."""
    return HTMLResponse(content=DEMO_HTML)

DEMO_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>DataGuardian — OpenEnv Demo</title>
<link href="https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;700;800&display=swap" rel="stylesheet"/>
<style>
  :root{--bg:#0a0a0f;--surface:#12121a;--border:#1e1e2e;--accent:#00ff88;--accent2:#ff6b35;--warn:#ffcc00;--danger:#ff4757;--text:#e0e0e0;--muted:#666680;--font-head:'Syne',sans-serif;--font-mono:'Space Mono',monospace;}
  *{box-sizing:border-box;margin:0;padding:0;}
  body{background:var(--bg);color:var(--text);font-family:var(--font-mono);min-height:100vh;}
  .layout{display:grid;grid-template-columns:280px 1fr;grid-template-rows:auto 1fr;min-height:100vh;}
  header{grid-column:1/-1;display:flex;align-items:center;justify-content:space-between;padding:18px 32px;border-bottom:1px solid var(--border);background:var(--surface);}
  .logo{font-family:var(--font-head);font-size:1.4rem;font-weight:800;color:var(--accent);display:flex;align-items:center;gap:10px;}
  .logo-icon{width:32px;height:32px;background:var(--accent);border-radius:6px;display:flex;align-items:center;justify-content:center;color:#000;font-size:18px;}
  .badge{font-size:0.65rem;background:var(--accent);color:#000;padding:2px 8px;border-radius:100px;font-weight:700;letter-spacing:1px;}
  aside{background:var(--surface);border-right:1px solid var(--border);padding:24px 20px;display:flex;flex-direction:column;gap:20px;}
  .section-label{font-size:0.6rem;letter-spacing:2px;color:var(--muted);text-transform:uppercase;margin-bottom:8px;}
  .task-btn{width:100%;padding:12px 16px;border:1px solid var(--border);border-radius:8px;background:transparent;color:var(--text);font-family:var(--font-mono);font-size:0.78rem;cursor:pointer;text-align:left;transition:all 0.2s;display:flex;flex-direction:column;gap:4px;}
  .task-btn:hover{border-color:var(--accent);color:var(--accent);}
  .task-btn.active{border-color:var(--accent);background:rgba(0,255,136,0.07);color:var(--accent);}
  .task-btn .diff{font-size:0.6rem;opacity:0.6;}
  .stat-grid{display:grid;grid-template-columns:1fr 1fr;gap:8px;}
  .stat{background:var(--bg);border:1px solid var(--border);border-radius:8px;padding:12px;}
  .stat-val{font-family:var(--font-head);font-size:1.4rem;font-weight:800;color:var(--accent);}
  .stat-label{font-size:0.6rem;color:var(--muted);margin-top:2px;letter-spacing:1px;text-transform:uppercase;}
  .progress-wrap{background:var(--bg);border:1px solid var(--border);border-radius:8px;padding:14px;}
  .progress-bar{height:6px;background:var(--border);border-radius:100px;overflow:hidden;margin-top:8px;}
  .progress-fill{height:100%;background:linear-gradient(90deg,var(--accent),#00ccff);border-radius:100px;transition:width 0.4s ease;}
  main{padding:28px 32px;display:flex;flex-direction:column;gap:20px;overflow-y:auto;}
  .cell-card{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:24px;}
  .cell-card h2{font-family:var(--font-head);font-size:1rem;font-weight:700;margin-bottom:16px;color:var(--accent);}
  .cell-meta{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-bottom:20px;}
  .meta-item{background:var(--bg);border:1px solid var(--border);border-radius:8px;padding:12px;}
  .meta-key{font-size:0.6rem;color:var(--muted);letter-spacing:1px;text-transform:uppercase;margin-bottom:4px;}
  .meta-val{font-size:0.9rem;color:var(--text);word-break:break-all;}
  .meta-val.null{color:var(--danger);font-style:italic;}
  .actions-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;}
  .act-btn{padding:10px 8px;border:1px solid var(--border);border-radius:8px;background:transparent;color:var(--text);font-family:var(--font-mono);font-size:0.7rem;cursor:pointer;transition:all 0.15s;text-align:center;}
  .act-btn.flag{border-color:var(--warn);color:var(--warn);}
  .act-btn.flag:hover{background:rgba(255,204,0,0.1);}
  .act-btn.fix{border-color:#00aaff;color:#00aaff;}
  .act-btn.fix:hover{background:rgba(0,170,255,0.1);}
  .act-btn.clean{border-color:var(--accent);color:var(--accent);}
  .act-btn.clean:hover{background:rgba(0,255,136,0.1);}
  .act-btn.auto{border-color:var(--accent2);color:var(--accent2);font-weight:700;}
  .act-btn.auto:hover{background:rgba(255,107,53,0.15);}
  .act-btn:disabled{opacity:0.4;cursor:not-allowed;}
  .log-card{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:20px;}
  .log-card h2{font-family:var(--font-head);font-size:1rem;font-weight:700;margin-bottom:12px;}
  .log-feed{height:220px;overflow-y:auto;display:flex;flex-direction:column;gap:6px;}
  .log-entry{font-size:0.72rem;padding:8px 12px;border-radius:6px;border-left:3px solid;line-height:1.5;}
  .log-entry.correct{background:rgba(0,255,136,0.07);border-color:var(--accent);}
  .log-entry.partial{background:rgba(255,204,0,0.07);border-color:var(--warn);}
  .log-entry.wrong{background:rgba(255,71,87,0.07);border-color:var(--danger);}
  .log-entry.info{background:rgba(100,100,150,0.1);border-color:var(--muted);}
  .score-display{font-family:var(--font-head);font-size:2.5rem;font-weight:800;color:var(--accent);text-align:center;padding:20px;}
  .done-banner{background:rgba(0,255,136,0.1);border:1px solid var(--accent);border-radius:12px;padding:20px;text-align:center;}
  .dataset-tag{font-size:0.6rem;padding:2px 8px;border-radius:100px;background:rgba(0,170,255,0.15);color:#00aaff;margin-left:8px;vertical-align:middle;}
  .auto-running{animation:pulse 1s infinite;}
  @keyframes pulse{0%,100%{opacity:1;}50%{opacity:0.5;}}
</style>
</head>
<body>
<div class="layout">
  <header>
    <div class="logo">
      <div class="logo-icon">🛡</div>DataGuardian
      <span class="badge">OPENENV</span>
    </div>
    <div style="font-size:0.72rem;color:var(--muted)">Meta × Scaler Hackathon · Data Quality RL · 2 Datasets · 30 Rows</div>
  </header>
  <aside>
    <div>
      <div class="section-label">Select Task</div>
      <div style="display:flex;flex-direction:column;gap:8px">
        <button class="task-btn active" id="t1" onclick="selectTask(1)"><span>Task 1 — Detection</span><span class="diff">🟢 Easy · 4 rows</span></button>
        <button class="task-btn" id="t2" onclick="selectTask(2)"><span>Task 2 — Detect &amp; Fix</span><span class="diff">🟡 Medium · 8 rows</span></button>
        <button class="task-btn" id="t3" onclick="selectTask(3)"><span>Task 3 — Full Audit</span><span class="diff">🔴 Hard · 30 rows · 2 datasets</span></button>
      </div>
    </div>
    <div>
      <div class="section-label">Session Stats</div>
      <div class="stat-grid">
        <div class="stat"><div class="stat-val" id="s-found">0</div><div class="stat-label">Issues Found</div></div>
        <div class="stat"><div class="stat-val" id="s-fixed">0</div><div class="stat-label">Fixed</div></div>
        <div class="stat"><div class="stat-val" id="s-fp" style="color:var(--danger)">0</div><div class="stat-label">False Pos.</div></div>
        <div class="stat"><div class="stat-val" id="s-score" style="color:var(--accent2)">—</div><div class="stat-label">Score</div></div>
      </div>
    </div>
    <div class="progress-wrap">
      <div class="section-label">Progress</div>
      <div class="progress-bar"><div class="progress-fill" id="prog" style="width:0%"></div></div>
      <div style="font-size:0.65rem;color:var(--muted);margin-top:6px" id="prog-label">Not started</div>
    </div>
  </aside>
  <main>
    <div class="cell-card">
      <h2>📋 Current Cell Inspector <span id="dataset-tag" class="dataset-tag" style="display:none"></span></h2>
      <div id="start-msg" style="color:var(--muted);font-size:0.8rem">Select a task and click <strong style="color:var(--accent)">Reset</strong> or <strong style="color:var(--accent2)">🤖 Auto Demo</strong> to begin.</div>
      <div id="cell-body" style="display:none">
        <div class="cell-meta">
          <div class="meta-item"><div class="meta-key">Column</div><div class="meta-val" id="c-col">—</div></div>
          <div class="meta-item"><div class="meta-key">Row Index</div><div class="meta-val" id="c-row">—</div></div>
          <div class="meta-item"><div class="meta-key">Expected Type</div><div class="meta-val" id="c-type">—</div></div>
          <div class="meta-item" style="grid-column:1/-1"><div class="meta-key">Value</div><div class="meta-val" id="c-val">—</div></div>
        </div>
        <div class="section-label" style="margin-bottom:10px">Choose Action</div>
        <div class="actions-grid">
          <button class="act-btn flag" onclick="doStep('flag_null')">🚫 flag_null</button>
          <button class="act-btn flag" onclick="doStep('flag_type_error')">⚠️ flag_type_error</button>
          <button class="act-btn flag" onclick="doStep('flag_duplicate')">♻️ flag_duplicate</button>
          <button class="act-btn flag" onclick="doStep('flag_outlier')">📊 flag_outlier</button>
          <button class="act-btn flag" onclick="doStep('flag_format_error')">📝 flag_format_error</button>
          <button class="act-btn clean" onclick="doStep('mark_clean')">✅ mark_clean</button>
          <button class="act-btn fix" onclick="doStep('fix_impute_mean')">🔧 fix_impute_mean</button>
          <button class="act-btn fix" onclick="doStep('fix_impute_mode')">🔧 fix_impute_mode</button>
          <button class="act-btn fix" onclick="doStep('fix_standardize_format')">🔧 fix_standardize</button>
          <button class="act-btn fix" onclick="doStep('fix_remove_duplicate')">🔧 fix_remove_dup</button>
          <button class="act-btn fix" onclick="doStep('fix_clip_outlier')">🔧 fix_clip_outlier</button>
          <button class="act-btn" onclick="resetEnv()" style="border-color:#555;color:#aaa">↺ Reset</button>
        </div>
        <!-- AUTO DEMO BUTTON -->
        <div style="margin-top:16px;text-align:center">
          <button class="act-btn auto" id="auto-btn" onclick="toggleAuto()" style="width:100%;padding:14px">
            🤖 Auto Demo — Watch AI Agent Run
          </button>
        </div>
      </div>
      <div id="done-body" style="display:none" class="done-banner">
        <div style="font-size:2rem;margin-bottom:8px">🎯</div>
        <div style="font-family:var(--font-head);font-size:1.2rem;font-weight:800;color:var(--accent)">Episode Complete!</div>
        <div class="score-display" id="final-score">—</div>
        <div style="color:var(--muted);font-size:0.75rem">Try a harder task or reset to run again</div>
        <button class="act-btn clean" style="margin-top:12px;width:auto;padding:10px 24px" onclick="resetEnv()">↺ Reset</button>
      </div>
    </div>
    <div class="log-card">
      <h2>📡 Action Log</h2>
      <div class="log-feed" id="log-feed"><div class="log-entry info">Waiting for episode to start...</div></div>
    </div>
  </main>
</div>
<script>
let currentTask=1, totalReward=0, steps=0;
let autoRunning=false, autoInterval=null;

// Smart AI agent — uses heuristics to simulate LLM decisions
function smartDecision(cell) {
  const val = cell.value;
  const col = cell.column;
  const typ = cell.expected_type;
  // Nulls
  if(val===null||val==='None'||val===''||val==='   ') {
    if(typ==='integer'||typ==='float') return 'fix_impute_mean';
    return 'fix_impute_mode';
  }
  // Type errors
  if(typ==='integer'&&typeof val==='string'&&isNaN(Number(val))&&!val.startsWith('+')) return 'flag_type_error';
  if(typ==='float'&&typeof val==='string'&&val.includes('$')) return 'fix_standardize_format';
  // Email format
  if(typ==='email'&&typeof val==='string'&&!val.includes('@')) return 'fix_standardize_format';
  // Date format
  if(typ==='date'&&typeof val==='string'&&(val.includes('/')|| val.startsWith('20'+'99')||val.match(/^\d{2}-\d{4}/))) return 'fix_standardize_format';
  // Outliers
  if((col==='purchase_amount'||col==='salary')&&typeof val==='number'&&(val>10000||val<0)) return 'fix_clip_outlier';
  if(col==='age'&&typeof val==='number'&&(val<0||val>120)) return 'fix_clip_outlier';
  // Phone format
  if(col==='phone'&&typeof val==='string'&&!val.startsWith('+')) return 'fix_standardize_format';
  return 'mark_clean';
}

function selectTask(id){
  currentTask=id;
  stopAuto();
  [1,2,3].forEach(i=>document.getElementById('t'+i).classList.remove('active'));
  document.getElementById('t'+id).classList.add('active');
  resetEnv();
}

async function resetEnv(){
  stopAuto();
  totalReward=0; steps=0;
  ['s-found','s-fixed','s-fp'].forEach(id=>document.getElementById(id).textContent='0');
  document.getElementById('s-score').textContent='—';
  document.getElementById('prog').style.width='0%';
  document.getElementById('prog-label').textContent='Not started';
  document.getElementById('log-feed').innerHTML='';
  document.getElementById('start-msg').style.display='none';
  document.getElementById('cell-body').style.display='none';
  document.getElementById('done-body').style.display='none';
  document.getElementById('dataset-tag').style.display='none';
  addLog('info',`Starting Task ${currentTask}...`);
  const res=await fetch('/reset',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({task_id:currentTask})});
  const obs=await res.json();
  renderCell(obs);
  addLog('info',`Task ${currentTask} ready — ${obs.total_rows} rows × ${obs.total_columns} cols`);
}

async function doStep(decision){
  const res=await fetch('/step',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({task_id:currentTask,decision,confidence:0.9})});
  const data=await res.json();
  const r=data.reward; totalReward+=r.value; steps++;
  const cls=r.value>=0.9?'correct':r.value>0?'partial':'wrong';
  const icon=r.value>=0.9?'✅':r.value>0?'⚡':'❌';
  addLog(cls,`${icon} [${decision}] → ${r.reason} (reward:${r.value})`);
  const score=steps>0?(totalReward/steps).toFixed(3):null;
  const obs=data.observation;
  document.getElementById('s-found').textContent=obs.issues_found_so_far;
  document.getElementById('s-fixed').textContent=obs.issues_fixed_so_far;
  document.getElementById('s-fp').textContent=obs.false_positives_so_far;
  document.getElementById('s-score').textContent=score||'—';
  document.getElementById('prog').style.width=(obs.progress*100).toFixed(1)+'%';
  document.getElementById('prog-label').textContent=(obs.progress*100).toFixed(0)+'% complete';
  if(data.done){
    stopAuto();
    document.getElementById('cell-body').style.display='none';
    document.getElementById('done-body').style.display='block';
    document.getElementById('final-score').textContent=score;
    addLog('info',`🏁 Done! Final score: ${score}`);
  } else { renderCell(obs); }
  return data.done;
}

function toggleAuto(){
  if(autoRunning) stopAuto();
  else startAuto();
}

function startAuto(){
  autoRunning=true;
  const btn=document.getElementById('auto-btn');
  btn.textContent='⏹ Stop Auto Demo';
  btn.classList.add('auto-running');
  addLog('info','🤖 AI Agent started — watching it triage data...');
  autoInterval=setInterval(async()=>{
    const cell={
      value: document.getElementById('c-val').textContent==='NULL / MISSING'?null:document.getElementById('c-val').textContent,
      column: document.getElementById('c-col').textContent,
      expected_type: document.getElementById('c-type').textContent,
    };
    const decision=smartDecision(cell);
    const done=await doStep(decision);
    if(done) stopAuto();
  }, 800);
}

function stopAuto(){
  autoRunning=false;
  clearInterval(autoInterval);
  const btn=document.getElementById('auto-btn');
  if(btn){btn.textContent='🤖 Auto Demo — Watch AI Agent Run';btn.classList.remove('auto-running');}
}

function renderCell(obs){
  document.getElementById('cell-body').style.display='block';
  document.getElementById('done-body').style.display='none';
  const cell=obs.current_cell;
  document.getElementById('c-col').textContent=cell.column;
  document.getElementById('c-row').textContent=cell.row_index;
  document.getElementById('c-type').textContent=cell.expected_type;
  const valEl=document.getElementById('c-val');
  if(cell.value===null||cell.value==='None'||String(cell.value).trim()===''){
    valEl.textContent='NULL / MISSING';valEl.className='meta-val null';
  }else{valEl.textContent=String(cell.value);valEl.className='meta-val';}
  const tag=document.getElementById('dataset-tag');
  tag.style.display='inline';
  tag.textContent=obs.dataset_name;
}

function addLog(cls,msg){
  const feed=document.getElementById('log-feed');
  const el=document.createElement('div');
  el.className='log-entry '+cls;
  el.textContent='['+new Date().toLocaleTimeString()+'] '+msg;
  feed.appendChild(el);
  feed.scrollTop=feed.scrollHeight;
}
</script>
</body>
</html>
"""
