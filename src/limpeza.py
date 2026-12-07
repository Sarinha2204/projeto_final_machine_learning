import pandas as pd

COLUNAS_DESCARTAR = ["Student_ID"]
ALVO = "Overall_Impact"

FEATURES_NUMERICAS = [
    "Daily_Usage_Hours",
    "Mental_Health_Index",
    "Perceived_Stress_Score",
    "Academic_Performance_GPA",
    "Sleep_Duration_Hours",
    "Sleep_Quality_Score",
]

FEATURES_CATEGORICAS = ["Primary_Platform"]


def limpar(df: pd.DataFrame) -> pd.DataFrame:
    """Remove colunas identificadoras e duplicados antes do split treino/teste."""
    df_limpo = df.copy()
    colunas_existentes = [c for c in COLUNAS_DESCARTAR if c in df_limpo.columns]
    if colunas_existentes:
        df_limpo = df_limpo.drop(columns=colunas_existentes)
    df_limpo = df_limpo.drop_duplicates().reset_index(drop=True)
    return df_limpo