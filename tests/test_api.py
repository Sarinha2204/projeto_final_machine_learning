import sys
from pathlib import Path

# Garante que a raiz do projeto esteja no PYTHONPATH ao rodar pytest diretamente
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)


PAYLOAD_VALIDO = {
    "Daily_Usage_Hours": 4.5,
    "Mental_Health_Index": 68.0,
    "Perceived_Stress_Score": 16.0,
    "Academic_Performance_GPA": 3.2,
    "Sleep_Duration_Hours": 7.0,
    "Sleep_Quality_Score": 4,
    "Primary_Platform": "Instagram"
}

def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"

def test_predict_valido():
    resp = client.post("/predict", json=PAYLOAD_VALIDO)
    assert resp.status_code == 200
    body = resp.json()
    assert body["impacto_previsto"] in ["Beneficial", "Neutral", "Negative"]
    assert abs(sum(body["probabilidades"].values()) - 1.0) < 1e-2

def test_predict_campo_opcional_nulo():
    payload = PAYLOAD_VALIDO.copy()
    payload["Perceived_Stress_Score"] = None
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200

def test_predict_fora_de_faixa_retorna_422():
    payload = PAYLOAD_VALIDO.copy()
    payload["Daily_Usage_Hours"] = 30.0  # > 24h
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422

def test_predict_categoria_invalida_retorna_422():
    payload = PAYLOAD_VALIDO.copy()
    payload["Primary_Platform"] = "Orkut"
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422

def test_predict_campo_extra_retorna_422():
    payload = PAYLOAD_VALIDO.copy()
    payload["campo_desconhecido"] = 123
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422