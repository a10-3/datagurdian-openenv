from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from typing import Optional
from env import DataGuardianEnv, Action, Observation

app = FastAPI(title="DataGuardian OpenEnv", version="1.0.0")

_envs = {}

@app.get("/")
def root():
    return {"name": "DataGuardian OpenEnv", "version": "1.0.0", "tasks": [1,2,3], "status": "ok", "endpoints": ["/reset","/step","/state","/tasks","/demo"]}

@app.post("/reset")
async def reset(request: Request):
    try:
        body = await request.json()
        task_id = int(body.get("task_id", 1)) if body else 1
    except Exception:
        task_id = 1
    if task_id not in (1,2,3):
        task_id = 1
    env = DataGuardianEnv(task_id=task_id)
    obs = env.reset()
    _envs[task_id] = env
    _envs[1] = env
    return obs.dict()

@app.post("/step")
def step(req: dict):
    task_id = req.get("task_id", 1)
    env = _envs.get(task_id)
    if env is None:
        env = DataGuardianEnv(task_id=task_id)
        env.reset()
        _envs[task_id] = env
    action = Action(decision=req.get("decision","mark_clean"), confidence=req.get("confidence",0.9))
    obs, reward, done, info = env.step(action)
    return {"observation": obs.dict(), "reward": reward.dict(), "done": done, "info": info}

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
    return {"tasks": [
        {"id":1,"name":"Issue Detection","difficulty":"easy"},
        {"id":2,"name":"Detect & Fix","difficulty":"medium"},
        {"id":3,"name":"Full Pipeline Audit","difficulty":"hard"}
    ]}

@app.get("/demo", response_class=HTMLResponse)
def demo():
    return HTMLResponse("<h1>DataGuardian OpenEnv</h1><p>API is running! Use /reset, /step, /state endpoints.</p>")
