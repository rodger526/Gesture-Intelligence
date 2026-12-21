
from fastapi.testclient import TestClient

from app.main import app


def test_health_endpoint():
    with TestClient(app) as client:
        response = client.get("/api/health")

        assert response.status_code == 200

        data = response.json()

        assert data["status"] == "ok"
        assert data["engine_ready"] is True
        assert data["version"] == "2.0.0-dev"
