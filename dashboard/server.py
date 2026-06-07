"""FastAPI dashboard with WebSocket updates."""

from __future__ import annotations

import asyncio
import logging
import secrets
import threading
from collections import deque
from typing import Any

import uvicorn
from fastapi import Depends, FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials

from common import config

logger = logging.getLogger(__name__)

app = FastAPI(title="Distributed Training Dashboard")
security = HTTPBasic()

_state_lock = threading.RLock()
_state: dict[str, Any] = {
    "head_id": -1,
    "head_address": "",
    "sync_round": 0,
    "workers": {i: {"online": False, "sync_round": 0} for i in range(len(config.WORKER_LIST))},
    "loss_history": [],
    "loss_by_round": {},
    "paxos_events": deque(maxlen=50),
    "transfer_ms": [],
}
_clients: set[WebSocket] = set()
_loop: asyncio.AbstractEventLoop | None = None


def _verify(credentials: HTTPBasicCredentials = Depends(security)) -> str:
    ok_user = secrets.compare_digest(credentials.username, config.DASHBOARD_USER)
    ok_pass = secrets.compare_digest(credentials.password, config.DASHBOARD_PASSWORD)
    if not (ok_user and ok_pass):
        from fastapi import HTTPException

        raise HTTPException(status_code=401, detail="Unauthorized")
    return credentials.username


def get_state_snapshot() -> dict:
    with _state_lock:
        return {
            "head_id": _state["head_id"],
            "head_address": _state["head_address"],
            "sync_round": _state["sync_round"],
            "workers": dict(_state["workers"]),
            "loss_history": list(_state["loss_history"][-100:]),
            "paxos_events": list(_state["paxos_events"]),
            "transfer_ms": list(_state["transfer_ms"][-100:]),
        }


def update_state(event: dict) -> None:
    with _state_lock:
        etype = event.get("type", "")
        if etype == "head_change":
            _state["head_id"] = event.get("head_id", -1)
            if event.get("head_id", -1) >= 0:
                hid = event["head_id"]
                if hid < len(config.PS_LIST):
                    _state["head_address"] = config.PS_LIST[hid]
            _state["paxos_events"].appendleft(
                f"Head change -> PS{event.get('head_id')} (is_head={event.get('is_head')})"
            )
        elif etype == "sync_round":
            _state["sync_round"] = event.get("sync_round", _state["sync_round"])
            _state["transfer_ms"].append(event.get("transfer_ms", 0))
            _state["paxos_events"].appendleft(
                f"Committed slot={event.get('slot')} sync_round={event.get('sync_round')}"
            )
        elif etype == "worker_heartbeat":
            wid = event.get("worker_id", 0)
            _state["workers"][wid] = {
                "online": True,
                "sync_round": event.get("sync_round", 0),
            }
        elif etype == "worker_status":
            wid = event.get("worker_id", 0)
            prev = _state["workers"].get(wid, {"online": False, "sync_round": 0})
            _state["workers"][wid] = {
                "online": bool(event.get("online", False)),
                "sync_round": prev.get("sync_round", 0),
            }
        elif etype == "loss":
            rnd = int(event.get("sync_round", 0))
            wid = int(event.get("worker_id", 0))
            loss = float(event.get("loss", 0.0))
            if loss > 0 and rnd > 0:
                by_round = _state.setdefault("loss_by_round", {})
                by_round.setdefault(rnd, {})[wid] = loss
                _state["loss_history"] = [
                    {
                        "round": r,
                        "loss": sum(vals.values()) / len(vals),
                        "worker_id": -1,
                    }
                    for r, vals in sorted(by_round.items())
                ][-100:]
        elif etype == "ps_start":
            _state["head_id"] = event.get("head_id", -1)

    snapshot = get_state_snapshot()
    if _loop and _loop.is_running():
        asyncio.run_coroutine_threadsafe(_broadcast(snapshot), _loop)


async def _broadcast(payload: dict) -> None:
    dead = []
    for ws in list(_clients):
        try:
            await ws.send_json(payload)
        except Exception:  # noqa: BLE001
            dead.append(ws)
    for ws in dead:
        _clients.discard(ws)


@app.get("/health")
def health(_user: str = Depends(_verify)):
    return {"status": "ok"}


@app.get("/")
def index(_user: str = Depends(_verify)):
    static_path = config.PROJECT_ROOT / "dashboard" / "static" / "index.html"
    return FileResponse(static_path)


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    _clients.add(ws)
    try:
        await ws.send_json(get_state_snapshot())
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        _clients.discard(ws)


def start_dashboard_thread() -> threading.Thread:
    global _loop

    def _run() -> None:
        global _loop
        _loop = asyncio.new_event_loop()
        asyncio.set_event_loop(_loop)
        uvicorn.run(app, host="0.0.0.0", port=config.DASHBOARD_PORT, log_level="warning")

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    logger.info("Dashboard started on port %d", config.DASHBOARD_PORT)
    return thread
