import sys
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

# Garante importação a partir da raiz do repositório
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.main import app

client = TestClient(app)

PAYLOAD_BENEFICIAL = {
    "Daily_Usage_Hours": 2.0,
    "Mental_Health_Index": 88.0,
    "Perceived_Stress_Score": 8.0,
    "Academic_Performance_GPA": 3.8,
    "Sleep_Duration_Hours": 8.0,
    "Sleep_Quality_Score": 5,
    "Primary_Platform": "LinkedIn",
}

PAYLOAD_NEGATIVE = {
    "Daily_Usage_Hours": 9.5,
    "Mental_Health_Index": 34.0,
    "Perceived_Stress_Score": 36.0,
    "Academic_Performance_GPA": 2.1,
    "Sleep_Duration_Hours": 4.5,
    "Sleep_Quality_Score": 1,
    "Primary_Platform": "TikTok",
}


# ------------------------------------------------------------------------------
# 1. Testes de Infraestrutura, Metadados e Interface
# ------------------------------------------------------------------------------
def test_rota_raiz_html():
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]


def test_health_check():
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "versao" in body
    assert "sklearn" in body


def test_meta_endpoint():
    resp = client.get("/meta")
    assert resp.status_code == 200
    meta = resp.json()
    assert meta["metrica"] == "f1_macro"
    assert set(meta["classes"]) == {"Beneficial", "Neutral", "Negative"}
    assert "entradas" in meta
    assert "teste" in meta


# ------------------------------------------------------------------------------
# 2. Testes Funcionais de Predição (Casos Válidos e Perfis Clínicos)
# ------------------------------------------------------------------------------
def test_predict_perfil_beneficial():
    resp = client.post("/predict", json=PAYLOAD_BENEFICIAL)
    assert resp.status_code == 200
    body = resp.json()
    assert body["impacto_previsto"] == "Beneficial"
    assert abs(sum(body["probabilidades"].values()) - 1.0) < 1e-2
    assert body["orientacao"]["cor"] == "success"


def test_predict_perfil_negative():
    resp = client.post("/predict", json=PAYLOAD_NEGATIVE)
    assert resp.status_code == 200
    body = resp.json()
    assert body["impacto_previsto"] == "Negative"
    assert abs(sum(body["probabilidades"].values()) - 1.0) < 1e-2
    assert body["orientacao"]["cor"] == "danger"


def test_predict_estresse_opcional_nulo():
    """Garante que o pipeline imputa a mediana quando Perceived_Stress_Score é None."""
    payload = PAYLOAD_BENEFICIAL.copy()
    payload["Perceived_Stress_Score"] = None
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    assert resp.json()["impacto_previsto"] in ["Beneficial", "Neutral", "Negative"]


def test_predict_limites_exatos_aceitos():
    """Valores exatamente nas bordas (min e max) devem ser aceitos (HTTP 200)."""
    payload_borda = {
        "Daily_Usage_Hours": 0.0,
        "Mental_Health_Index": 100.0,
        "Perceived_Stress_Score": 0.0,
        "Academic_Performance_GPA": 4.0,
        "Sleep_Duration_Hours": 24.0,
        "Sleep_Quality_Score": 1,
        "Primary_Platform": "YouTube",
    }
    resp = client.post("/predict", json=payload_borda)
    assert resp.status_code == 200


# ------------------------------------------------------------------------------
# 3. Testes de Contrato Pydantic (Validação de Faixa, Categoria e Extra=Forbid)
# ------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "campo,valor_invalido",
    [
        ("Daily_Usage_Hours", -1.0),
        ("Daily_Usage_Hours", 25.0),
        ("Mental_Health_Index", -5.0),
        ("Mental_Health_Index", 105.0),
        ("Perceived_Stress_Score", -1.0),
        ("Perceived_Stress_Score", 45.0),
        ("Academic_Performance_GPA", -0.1),
        ("Academic_Performance_GPA", 4.5),
        ("Sleep_Duration_Hours", -2.0),
        ("Sleep_Duration_Hours", 26.0),
        ("Sleep_Quality_Score", 0),
        ("Sleep_Quality_Score", 6),
        ("Primary_Platform", "Orkut"),
    ],
)
def test_predict_valores_invalidos_retornam_422(campo, valor_invalido):
    payload = PAYLOAD_BENEFICIAL.copy()
    payload[campo] = valor_invalido
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422


def test_predict_campo_extra_bloqueado_422():
    payload = PAYLOAD_BENEFICIAL.copy()
    payload["Student_ID"] = 9999
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422


def test_predict_campo_obrigatorio_faltando_422():
    payload = PAYLOAD_BENEFICIAL.copy()
    del payload["Daily_Usage_Hours"]
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422