"""
DataGuardian — FastAPI Server
Serves OpenEnv endpoints + a stunning live demo UI.
Runs on port 7860 for Hugging Face Spaces.
"""

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from typing import Optional
from env import DataGuardianEnv, Action, Observation

app = FastAPI(title="DataGuardian OpenEnv", version="1.0.0")

# In-memory session store
_envs: dict[int, DataGuardianEnv] = {}

# ── Request models ────────────────────────────────────────────

class StepRequest(BaseModel):
    task_id: Optional[int] = 1
    decision: str
    confidence: Optional[float] = 0.9

# ── OpenEnv endpoints ─────────────────────────────────────────

@app.get("/")
def root():
    return {
        "name":    "DataGuardian OpenEnv",
        "version": "1.0.0",
        "tasks":   [1, 2, 3],
        "status":  "ok",
        "endpoints": ["/reset", "/step", "/state", "/tasks", "/demo"]
    }

@app.post("/reset")
async def reset(request: Request):
    """Accept empty body OR json body - works with all checkers."""
    try:
        body = await request.json()
        task_id = int(body.get("task_id", 1)) if body else 1
    except Exception:
        task_id = 1
    if task_id not in (1, 2, 3):
        task_id = 1
    env = DataGuardianEnv(task_id=task_id)
    obs = env.reset()
    _envs[task_id] = env
    _envs[1] = env  # always store as default
    return obs.dict()

@app.post("/step")
def step(req: StepRequest):
    task_id = req.task_id or 1
    env = _envs.get(task_id)
    if env is None:
        # auto-reset if not initialized
        env = DataGuardianEnv(task_id=task_id)
        env.reset()
        _envs[task_id] = env
    valid = [
        "flag_null","flag_type_error","flag_duplicate","flag_outlier",
        "flag_format_error","fix_impute_mean","fix_impute_mode",
        "fix_standardize_format","fix_remove_duplicate","fix_clip_outlier","mark_clean"
    ]
    if req.decision not in valid:
        raise HTTPException(400, f"decision must be one of {valid}")
    action = Action(decision=req.decision, confidence=req.confidence or 0.9)
    obs, reward, done, info = env.step(action)
    return {
        "observation": obs.dict(),
        "reward":      reward.dict(),
        "done":        done,
        "info":        info,
    }

@app.get("/state")
def state(task_id: int = 1):
    env = _envs.get(task_id)
    if env is None:
        env = DataGuardianEnv(task_id=task_id)
        env.reset()
        _envs[task_id] = env
    return env.state()

@app.get("/tasks")
def list_tasks():
    return {
        "tasks": [
            {"id": 1, "name": "Issue Detection",     "difficulty": "easy",   "description": "Detect nulls, type errors, duplicates in 4 rows"},
            {"id": 2, "name": "Detect & Fix",        "difficulty": "medium", "description": "Detect and fix issues across 6 rows"},
            {"id": 3, "name": "Full Pipeline Audit", "difficulty": "hard",   "description": "Full 12-row audit: detect, fix, validate everything"},
        ]
    }


# ── Live Demo UI ──────────────────────────────────────────────

@app.get("/demo", response_class=HTMLResponse)
def demo():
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
  :root {
    --bg: #0a0a0f; --surface: #12121a; --border: #1e1e2e;
    --accent: #00ff88; --accent2: #ff6b35; --warn: #ffcc00;
    --danger: #ff4757; --text: #e0e0e0; --muted: #666680;
    --font-head: 'Syne', sans-serif; --font-mono: 'Space Mono', monospace;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: var(--bg); color: var(--text); font-family: var(--font-mono); min-height: 100vh; }
  .layout { display: grid; grid-template-columns: 280px 1fr; grid-template-rows: auto 1fr; min-height: 100vh; }
  header { grid-column: 1/-1; display: flex; align-items: center; justify-content: space-between;
    padding: 18px 32px; border-bottom: 1px solid var(--border); background: var(--surface); }
  .logo { font-family: var(--font-head); font-size: 1.4rem; font-weight: 800; color: var(--accent);
    letter-spacing: -0.5px; display: flex; align-items: center; gap: 10px; }
  .logo-icon { width: 32px; height: 32px; background: var(--accent); border-radius: 6px;
    display: flex; align-items: center; justify-content: center; color: #000; font-size: 18px; }
  .badge { font-size: 0.65rem; background: var(--accent); color: #000; padding: 2px 8px;
    border-radius: 100px; font-weight: 700; letter-spacing: 1px; }
  aside { background: var(--surface); border-right: 1px solid var(--border); padding: 24px 20px; display: flex; flex-direction: column; gap: 20px; }
  .section-label { font-size: 0.6rem; letter-spacing: 2px; color: var(--muted); text-transform: uppercase; margin-bottom: 8px; }
  .task-btn { width: 100%; padding: 12px 16px; border: 1px solid var(--border); border-radius: 8px;
    background: transparent; color: var(--text); font-family: var(--font-mono); font-size: 0.78rem;
    cursor: pointer; text-align: left; transition: all 0.2s; display: flex; flex-direction: column; gap: 4px; }
  .task-btn:hover { border-color: var(--accent); color: var(--accent); }
  .task-btn.active { border-color: var(--accent); background: rgba(0,255,136,0.07); color: var(--accent); }
  .task-btn .diff { font-size: 0.6rem; opacity: 0.6; }
  .stat-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  .stat { background: var(--bg); border: 1px solid var(--border); border-radius: 8px; padding: 12px; }
  .stat-val { font-family: var(--font-head); font-size: 1.4rem; font-weight: 800; color: var(--accent); }
  .stat-label { font-size: 0.6rem; color: var(--muted); margin-top: 2px; letter-spacing: 1px; text-transform: uppercase; }
  .progress-wrap { background: var(--bg); border: 1px solid var(--border); border-radius: 8px; padding: 14px; }
  .progress-bar { height: 6px; background: var(--border); border-radius: 100px; overflow: hidden; margin-top: 8px; }
  .progress-fill { height: 100%; background: linear-gradient(90deg, var(--accent), #00ccff); border-radius: 100px; transition: width 0.4s ease; }
  main { padding: 28px 32px; display: flex; flex-direction: column; gap: 20px; overflow-y: auto; }
  .cell-card { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 24px; }
  .cell-card h2 { font-family: var(--font-head); font-size: 1rem; font-weight: 700; margin-bottom: 16px; color: var(--accent); }
  .cell-meta { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin-bottom: 20px; }
  .meta-item { background: var(--bg); border: 1px solid var(--border); border-radius: 8px; padding: 12px; }
  .meta-key { font-size: 0.6rem; color: var(--muted); letter-spacing: 1px; text-transform: uppercase; margin-bottom: 4px; }
  .meta-val { font-size: 0.9rem; color: var(--text); word-break: break-all; }
  .meta-val.null { color: var(--danger); font-style: italic; }
  .actions-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }
  .act-btn { padding: 10px 8px; border: 1px solid var(--border); border-radius: 8px;
    background: transparent; color: var(--text); font-family: var(--font-mono); font-size: 0.7rem;
    cursor: pointer; transition: all 0.15s; text-align: center; }
  .act-btn.flag { border-color: var(--warn); color: var(--warn); }
  .act-btn.flag:hover { background: rgba(255,204,0,0.1); }
  .act-btn.fix  { border-color: #00aaff; color: #00aaff; }
  .act-btn.fix:hover  { background: rgba(0,170,255,0.1); }
  .act-btn.clean { border-color: var(--accent); color: var(--accent); }
  .act-btn.clean:hover { background: rgba(0,255,136,0.1); }
  .log-card { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 20px; flex: 1; }
  .log-card h2 { font-family: var(--font-head); font-size: 1rem; font-weight: 700; margin-bottom: 12px; }
  .log-feed { height: 200px; overflow-y: auto; display: flex; flex-direction: column; gap: 6px; }
  .log-entry { font-size: 0.72rem; padding: 8px 12px; border-radius: 6px; border-left: 3px solid; line-height: 1.5; }
  .log-entry.correct  { background: rgba(0,255,136,0.07); border-color: var(--accent); }
  .log-entry.partial  { background: rgba(255,204,0,0.07);  border-color: var(--warn); }
  .log-entry.wrong    { background: rgba(255,71,87,0.07);   border-color: var(--danger); }
  .log-entry.info     { background: rgba(100,100,150,0.1);  border-color: var(--muted); }
  .score-display { font-family: var(--font-head); font-size: 2.5rem; font-weight: 800; color: var(--accent); text-align: center; padding: 20px; }
  .done-banner { background: rgba(0,255,136,0.1); border: 1px solid var(--accent); border-radius: 12px; padding: 20px; text-align: center; }
</style>
</head>
<body>
<div class="layout">
  <header>
    <div class="logo"><div class="logo-icon">🛡</div>DataGuardian<span class="badge">OPENENV</span></div>
    <div style="font-size:0.72rem;color:var(--muted)">Meta × Scaler Hackathon · Data Quality RL Environment</div>
  </header>
  <aside>
    <div>
      <div class="section-label">Select Task</div>
      <div style="display:flex;flex-direction:column;gap:8px">
        <button class="task-btn active" id="t1" onclick="selectTask(1)"><span>Task 1 — Issue Detection</span><span class="diff">🟢 Easy · 4 rows</span></button>
        <button class="task-btn" id="t2" onclick="selectTask(2)"><span>Task 2 — Detect &amp; Fix</span><span class="diff">🟡 Medium · 6 rows</span></button>
        <button class="task-btn" id="t3" onclick="selectTask(3)"><span>Task 3 — Full Audit</span><span class="diff">🔴 Hard · 12 rows</span></button>
      </div>
    </div>
    <div>
      <div class="section-label">Session Stats</div>
      <div class="stat-grid">
        <div class="stat"><div class="stat-val" id="s-found">0</div><div class="stat-label">Issues Found</div></div>
        <div class="stat"><div class="stat-val" id="s-fixed">0</div><div class="stat-label">Fixed</div></div>
        <div class="stat"><div class="stat-val" id="s-step">0</div><div class="stat-label">Step</div></div>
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
    <div class="cell-card" id="cell-card">
      <h2>📋 Current Cell Inspector</h2>
      <div id="start-msg" style="color:var(--muted);font-size:0.8rem">Select a task and click <strong style="color:var(--accent)">Start / Reset</strong> to begin.</div>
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
      </div>
      <div id="done-body" style="display:none" class="done-banner">
        <div style="font-size:2rem;margin-bottom:8px">🎯</div>
        <div style="font-family:var(--font-head);font-size:1.2rem;font-weight:800;color:var(--accent)">Episode Complete!</div>
        <div class="score-display" id="final-score">—</div>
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
let currentTask=1,totalReward=0,steps=0;
function selectTask(id){currentTask=id;[1,2,3].forEach(i=>document.getElementById('t'+i).classList.remove('active'));document.getElementById('t'+id).classList.add('active');resetEnv();}
async function resetEnv(){totalReward=0;steps=0;updateStats(0,0,0,null,0);document.getElementById('log-feed').innerHTML='';document.getElementById('start-msg').style.display='none';document.getElementById('cell-body').style.display='none';document.getElementById('done-body').style.display='none';addLog('info',`Starting Task ${currentTask}...`);const res=await fetch('/reset',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({task_id:currentTask})});const obs=await res.json();renderCell(obs);addLog('info',`Task ${currentTask} ready`);}
async function doStep(decision){const res=await fetch('/step',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({task_id:currentTask,decision,confidence:0.9})});const data=await res.json();const r=data.reward;totalReward+=r.value;steps++;const cls=r.value>=0.9?'correct':r.value>0?'partial':'wrong';const icon=r.value>=0.9?'✅':r.value>0?'⚡':'❌';addLog(cls,`${icon} [${decision}] → ${r.reason} (reward:${r.value})`);const score=steps>0?(totalReward/steps).toFixed(3):null;const obs=data.observation;updateStats(obs.issues_found_so_far,obs.issues_fixed_so_far,steps,score,obs.progress);if(data.done){document.getElementById('cell-body').style.display='none';document.getElementById('done-body').style.display='block';document.getElementById('final-score').textContent=score;addLog('info',`🏁 Done! Score:${score}`);}else{renderCell(obs);}}
function renderCell(obs){document.getElementById('cell-body').style.display='block';document.getElementById('done-body').style.display='none';const cell=obs.current_cell;document.getElementById('c-col').textContent=cell.column;document.getElementById('c-row').textContent=cell.row_index;document.getElementById('c-type').textContent=cell.expected_type;const valEl=document.getElementById('c-val');if(cell.value===null||cell.value==='None'||cell.value===''){valEl.textContent='NULL / MISSING';valEl.className='meta-val null';}else{valEl.textContent=String(cell.value);valEl.className='meta-val';}}
function updateStats(found,fixed,step,score,progress){document.getElementById('s-found').textContent=found;document.getElementById('s-fixed').textContent=fixed;document.getElementById('s-step').textContent=step;document.getElementById('s-score').textContent=score!==null?score:'—';document.getElementById('prog').style.width=(progress*100).toFixed(1)+'%';document.getElementById('prog-label').textContent=(progress*100).toFixed(0)+'% complete';}
function addLog(cls,msg){const feed=document.getElementById('log-feed');const el=document.createElement('div');el.className='log-entry '+cls;el.textContent='['+new Date().toLocaleTimeString()+'] '+msg;feed.appendChild(el);feed.scrollTop=feed.scrollHeight;}
</script>
</body>
</html>
"""
