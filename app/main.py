from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from pathlib import Path
import joblib
import pandas as pd

app = FastAPI(
    title="API — Impacto das Redes Sociais na Vida Acadêmica",
    description="Predição baseada em Machine Learning (Gradient Boosting) integrada às escalas WHO-5 e PSS-10.",
    version="1.0.0"
)

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "data" / "models" / "pipeline.joblib"
STATIC_DIR = Path(__file__).resolve().parent / "static"

# Carregar o pipeline
try:
    pipeline = joblib.load(MODEL_PATH)
except Exception as e:
    raise RuntimeError(f"Erro ao carregar o modelo em {MODEL_PATH}: {e}")

# Contrato de entrada da API (validação automática via Pydantic)
class AvaliacaoEstudante(BaseModel):
    daily_usage_hours: float = Field(..., ge=0, le=24, description="Horas diárias nas redes sociais")
    academic_gpa: float = Field(..., ge=0, le=4.0, description="Desempenho acadêmico / GPA (0.0 a 4.0)")
    sleep_duration_hours: float = Field(..., ge=0, le=24, description="Horas médias de sono por noite")
    sleep_quality_score: int = Field(..., ge=1, le=5, description="Qualidade do sono (1 a 5)")
    primary_platform: str = Field(..., description="Rede social principal")
    respostas_who5: list[int] = Field(..., min_length=5, max_length=5, description="5 respostas do WHO-5 (0 a 5)")
    respostas_pss10: list[int] = Field(..., min_length=10, max_length=10, description="10 respostas do PSS-10 (0 a 4)")

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

@app.get("/")
def ler_interface():
    return FileResponse(STATIC_DIR / "index.html")

@app.post("/api/predict")
def prever_impacto(dados: AvaliacaoEstudante):
    # Validação das faixas individuais das escalas
    if any(n < 0 or n > 5 for n in dados.respostas_who5):
        raise HTTPException(status_code=400, detail="As respostas do WHO-5 devem estar entre 0 e 5.")
    if any(n < 0 or n > 4 for n in dados.respostas_pss10):
        raise HTTPException(status_code=400, detail="As respostas do PSS-10 devem estar entre 0 e 4.")

    # 1. Cálculo WHO-5: soma (0..25) * 4 -> escala padronizada 0..100
    mental_health_index = sum(dados.respostas_who5) * 4

    # 2. Cálculo PSS-10: itens 4, 5, 7 e 8 (índices 3, 4, 6, 7) têm pontuação invertida (4 - nota)
    indices_invertidos = {3, 4, 6, 7}
    perceived_stress_score = sum(
        (4 - nota if idx in indices_invertidos else nota)
        for idx, nota in enumerate(dados.respostas_pss10)
    )

    # 3. Montar DataFrame com exatamente os nomes de colunas esperados pelo ColumnTransformer
    df_entrada = pd.DataFrame([{
        "Daily_Usage_Hours": dados.daily_usage_hours,
        "Mental_Health_Index": mental_health_index,
        "Perceived_Stress_Score": perceived_stress_score,
        "Academic_Performance_GPA": dados.academic_gpa,
        "Sleep_Duration_Hours": dados.sleep_duration_hours,
        "Sleep_Quality_Score": dados.sleep_quality_score,
        "Primary_Platform": dados.primary_platform
    }])

    # 4. Executar predição
    classe_prevista = str(pipeline.predict(df_entrada)[0])
    probs_array = pipeline.predict_proba(df_entrada)[0]
    probabilidades = {
        str(classe): round(float(prob) * 100, 1)
        for classe, prob in zip(pipeline.classes_, probs_array)
    }

    return {
        "impacto": classe_prevista,
        "probabilidades": probabilidades,
        "indices_calculados": {
            "who5_score": mental_health_index,
            "pss10_score": perceived_stress_score
        }
    }