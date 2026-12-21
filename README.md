# AURA — Gesture Intelligence

**A privacy-first, real-time hand gesture interface powered by Python, MediaPipe, FastAPI and Docker.**

AURA explores a simple idea: your hands can become a natural input device. It detects hand landmarks in a live camera feed, interprets a compact gesture vocabulary and streams the results to a responsive dashboard.

> **Privacy by design:** camera frames are processed by the local AURA container. This starter implementation does not save video or images to disk.

## ✨ Features

- Real-time hand landmark detection with MediaPipe.
- Gesture interpretation: open palm, fist, victory, pinch, index finger and directional swipes.
- Live browser dashboard with landmark overlay, telemetry and recent activity.
- WebSocket transport for low-latency updates.
- Docker-first setup with a health check.
- No cloud account, API key or hosted inference required.

## Architecture

```text
Browser camera
    │ JPEG frames over WebSocket
    ▼
FastAPI WebSocket endpoint
    │
    ▼
OpenCV decode → MediaPipe Hands → GestureInterpreter
    │ JSON landmarks + gesture + telemetry
    ▼
Dashboard overlay and event feed
```

## Quick start (Docker)

Requirements: Docker Desktop (Windows/macOS) or Docker Engine + Compose (Linux).

```bash
git clone https://github.com/YOUR_USERNAME/AURA-Gesture-Intelligence.git
cd AURA-Gesture-Intelligence
docker compose up --build
```

Open **http://localhost:8000**, allow camera access and select **Activar cámara**.

Stop the service with `Ctrl+C`, or run:

```bash
docker compose down
```

## Run locally without Docker

Python 3.11 is recommended.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
uvicorn app.main:app --reload
```

Then open http://localhost:8000.

## Gesture vocabulary

| Gesture | Interpretation |
|---|---|
| Open palm | Presence / activate |
| Fist | Pause / stop |
| Victory (index + middle) | Change mode |
| Pinch (thumb + index) | Select |
| Index finger | Point / explore |
| Horizontal swipe | Navigate |

Gestures are interpreted with simple geometric rules and cooldowns. This keeps the starter project inspectable and easy to extend. It is not a biometric identity system.

## Project layout

```text
app/
  main.py                 FastAPI application and WebSocket endpoint
  vision/
    engine.py             MediaPipe + OpenCV processing
    gestures.py           Gesture interpretation
frontend/
  index.html              Dashboard markup
  styles.css              Dashboard design
  app.js                  Camera capture and WebSocket client
Dockerfile
docker-compose.yml
requirements.txt
```

## Camera and networking notes

- Camera access is granted to the **browser**, not to the Docker container. The browser sends frames to AURA over a WebSocket.
- `getUserMedia` works on `localhost` and secure HTTPS origins. For a remote deployment, configure HTTPS/WSS.
- This app processes one hand at a time and sends downscaled JPEG frames to reduce bandwidth.
- Performance depends on CPU, browser and camera resolution.

## Roadmap

- [ ] Add unit tests for gesture geometry and event cooldowns.
- [ ] Add temporal smoothing and per-user calibration.
- [ ] Add two-hand interaction and configurable gesture mappings.
- [ ] Add a gesture-sequence composer (macros).
- [ ] Add accessibility profiles and keyboard fallback.
- [ ] Add CI with GitHub Actions and container build verification.
- [ ] Add benchmark panel for end-to-end latency and inference throughput.

## Development principles

1. **Local-first:** do not transmit camera data to third-party services.
2. **Transparent:** show what the model detects and why an event was emitted.
3. **Composable:** keep vision, interpretation, transport and presentation separate.
4. **Honest metrics:** expose measured latency and server throughput instead of fabricated confidence.

## License

MIT. See [LICENSE](LICENSE).
