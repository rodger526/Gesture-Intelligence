
"""AURA Gesture Intelligence — Application Core."""

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from app.vision.engine import VisionEngine


BASE_DIR = Path(__file__).resolve().parent.parent
logger = logging.getLogger("aura")

MAX_FRAME_SIZE = 2 * 1024 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage the vision engine lifecycle."""

    logger.info("Starting AURA Vision Engine")

    engine = await asyncio.to_thread(VisionEngine)

    app.state.vision_engine = engine
    app.state.vision_lock = asyncio.Lock()

    logger.info("AURA Vision Engine ready")

    yield

    logger.info("Shutting down AURA")

    await asyncio.to_thread(engine.close)

    logger.info("AURA stopped")


app = FastAPI(
    title="AURA — Gesture Intelligence",
    description="Real-time AI hand gesture recognition platform.",
    version="2.0.0-dev",
    lifespan=lifespan,
)

app.mount(
    "/static",
    StaticFiles(directory=BASE_DIR / "frontend"),
    name="static",
)


@app.get("/", response_class=HTMLResponse)
async def home():
    return (
        BASE_DIR / "frontend" / "index.html"
    ).read_text(encoding="utf-8")


@app.get("/api/health")
async def health():
    engine = getattr(app.state, "vision_engine", None)

    return {
        "status": "ok" if engine else "starting",
        "service": "aura-gesture-intelligence",
        "version": app.version,
        "vision": "MediaPipe Tasks",
        "engine_ready": engine is not None,
    }


@app.websocket("/ws/vision")
async def vision_socket(ws: WebSocket):
    await ws.accept()

    engine = getattr(app.state, "vision_engine", None)
    lock = getattr(app.state, "vision_lock", None)

    if engine is None or lock is None:
        await ws.close(code=1013, reason="Vision engine unavailable")
        return

    # This initial release supports one active camera session.
    # This prevents different clients from sharing temporal gesture state.
    if lock.locked():
        await ws.close(
            code=1013,
            reason="Another vision session is active",
        )
        return

    await lock.acquire()

    previous = time.perf_counter()

    logger.info("Vision session connected")

    try:
        while True:
            frame_bytes = await ws.receive_bytes()

            if len(frame_bytes) > MAX_FRAME_SIZE:
                await ws.close(
                    code=1009,
                    reason="Frame exceeds maximum allowed size",
                )
                break

            # Move CPU-intensive image processing outside the event loop.
            result = await asyncio.to_thread(
                engine.process,
                frame_bytes,
            )

            now = time.perf_counter()
            result["server_fps"] = round(
                1 / max(now - previous, 1e-6),
                1,
            )
            previous = now

            await ws.send_json(result)

    except WebSocketDisconnect:
        logger.info("Vision client disconnected")

    except Exception:
        logger.exception("Unexpected vision WebSocket error")

        try:
            await ws.close(
                code=1011,
                reason="Internal vision processing error",
            )
        except Exception:
            pass

    finally:
        if lock.locked():
            lock.release()

        logger.info("Vision session closed")
