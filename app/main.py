from contextlib import asynccontextmanager
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pathlib import Path
import json
import time

from app.vision.engine import VisionEngine

BASE_DIR = Path(__file__).resolve().parent.parent
engine = VisionEngine()

@asynccontextmanager
async def lifespan(app: FastAPI):
    yield

app = FastAPI(title="AURA — Gesture Intelligence", version="1.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=BASE_DIR / "frontend"), name="static")

@app.get("/", response_class=HTMLResponse)
async def home():
    return (BASE_DIR / "frontend" / "index.html").read_text(encoding="utf-8")

@app.get("/api/health")
async def health():
    return {"status": "ok", "service": "aura-gesture-intelligence", "vision": "MediaPipe Hands"}

@app.websocket("/ws/vision")
async def vision_socket(ws: WebSocket):
    await ws.accept()
    previous = time.perf_counter()
    try:
        while True:
            frame_bytes = await ws.receive_bytes()
            result = engine.process(frame_bytes)
            now = time.perf_counter()
            result["server_fps"] = round(1 / max(now - previous, 1e-6), 1)
            previous = now
            await ws.send_text(json.dumps(result))
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        try:
            await ws.send_text(json.dumps({"error": str(exc)}))
        except Exception:
            pass
