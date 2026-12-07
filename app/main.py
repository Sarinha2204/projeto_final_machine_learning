import json
from pathlib import Path
from typing import Literal, Optional

import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from src.limpeza import limpar

# 1. Carregamento único dos artefatos exportados na Entrega 3
PIPELINE = joblib.load("models/pipeline.joblib")
with open("models/modelo.json", "r", encoding="utf-8") as f:
    META = json.load(f)

app = FastAPI(
    title="API — Impacto das Redes Sociais na Vida Estudantil",
    version=META.get("versao", "gb-v1"),
)


# 2. Contrato rigoroso de entrada (7 features vencedoras)
class Entrada(BaseModel):
    model_config = ConfigDict(extra="forbid")

    Daily_Usage_Hours: float = Field(..., ge=0.0, le=24.0, description="Horas diárias nas redes sociais")
    Mental_Health_Index: float = Field(..., ge=0.0, le=100.0, description="Índice de bem-estar WHO-5 (0 a 100)")
    Perceived_Stress_Score: Optional[float] = Field(None, ge=0.0, le=40.0, description="Escala de estresse PSS-10 (0 a 40)")
    Academic_Performance_GPA: float = Field(..., ge=0.0, le=4.0, description="Média acadêmica GPA (0.0 a 4.0)")
    Sleep_Duration_Hours: float = Field(..., ge=0.0, le=24.0, description="Horas de sono por noite")
    Sleep_Quality_Score: int = Field(..., ge=1, le=5, description="Qualidade do sono (1 a 5)")
    Primary_Platform: Literal[
        "Instagram", "TikTok", "YouTube", "Twitter",
        "LinkedIn", "Facebook", "WhatsApp", "Snapchat"
    ]


MENSAGENS_ORIENTACAO = {
    "Beneficial": {
        "titulo": "Impacto Positivo / Equilibrado",
        "descricao": "Os hábitos atuais indicam uso saudável das redes sociais, com bom equilíbrio entre bem-estar emocional, sono e desempenho acadêmico.",
        "cor": "success"
    },
    "Neutral": {
        "titulo": "Impacto Neutro / Atenção Moderada",
        "descricao": "O uso apresenta sinais intermediários. Vale monitorar o tempo diário de tela e a qualidade do sono para evitar sobrecarga.",
        "cor": "warning"
    },
    "Negative": {
        "titulo": "Alerta de Impacto Negativo",
        "descricao": "Combinação associada a maior estresse percebido ou queda de bem-estar. Recomenda-se reduzir o tempo de uso noturno e buscar apoio preventivo.",
        "cor": "danger"
    }
}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "versao": META.get("versao"),
        "sklearn": META.get("sklearn"),
    }


@app.get("/meta")
def get_meta():
    """Expõe os metadados do modelo.json para a interface web."""
    return META


@app.post("/predict")
def predict(dados: Entrada):
    # Converte para DataFrame e aplica a mesma função de limpeza do treino
    df_entrada = pd.DataFrame([dados.model_dump()])
    df_limpo = limpar(df_entrada)

    classe_predita = str(PIPELINE.predict(df_limpo)[0])
    probas = PIPELINE.predict_proba(df_limpo)[0]
    classes = [str(c) for c in PIPELINE.classes_]

    probabilidades = {cls: round(float(p), 4) for cls, p in zip(classes, probas)}

    return {
        "impacto_previsto": classe_predita,
        "probabilidades": probabilidades,
        "orientacao": MENSAGENS_ORIENTACAO.get(classe_predita, {}),
        "modelo_versao": META.get("versao", "gb-v1")
    }


# 3. Servir a interface web para o usuário leigo
if Path("app").exists():
    app.mount("/static", StaticFiles(directory="app"), name="static")

    @app.get("/")
    def index():
        return FileResponse("app/static/index.html")