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

# Carregado uma única vez na inicialização
PIPELINE = joblib.load("models/pipeline.joblib")
with open("models/modelo.json", "r", encoding="utf-8") as f:
    META = json.load(f)

app = FastAPI(title="API Impacto das Redes Sociais", version=META["versao"])

# Contrato rigoroso de entrada
class Entrada(BaseModel):
    model_config = ConfigDict(extra="forbid")

    Daily_Usage_Hours: float = Field(..., ge=0.0, le=24.0)
    Mental_Health_Index: float = Field(..., ge=0.0, le=100.0)
    Perceived_Stress_Score: Optional[float] = Field(None, ge=0.0, le=40.0)
    Academic_Performance_GPA: float = Field(..., ge=0.0, le=4.0)
    Sleep_Duration_Hours: float = Field(..., ge=0.0, le=24.0)
    Sleep_Quality_Score: int = Field(..., ge=1, le=5)
    Primary_Platform: Literal[
        "Instagram", "TikTok", "YouTube", "Twitter",
        "LinkedIn", "Facebook", "WhatsApp", "Snapchat"
    ]

@app.get("/health")
def health():
    return {"status": "ok", "modelo": META["versao"], "sklearn": META["sklearn"]}

@app.post("/predict")
def predict(dados: Entrada):
    df_entrada = pd.DataFrame([dados.model_dump()])
    df_limpo = limpar(df_entrada)

    classe_predita = PIPELINE.predict(df_limpo)[0]
    probas = PIPELINE.predict_proba(df_limpo)[0]
    classes = list(PIPELINE.classes_)

    return {
        "impacto_previsto": str(classe_predita),
        "probabilidades": {
            cls: round(float(p), 4) for cls, p in zip(classes, probas)
        }
    }

# Serve a interface web (app/index.html)
if Path("app").exists():
    app.mount("/static", StaticFiles(directory="app"), name="static")

    @app.get("/")
    def index():
        return FileResponse("app/index.html")