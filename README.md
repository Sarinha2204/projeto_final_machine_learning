# PROJETO FINAL ML

Alunos: Adilson Valentim, Raiany Mendes, Sara Mendes e Yasmin Silva

## Problema em uma frase
Dado as informações de uso de telas e saúde mental, prever o impacto das redes sociais ao longo da vida acadêmico para que os estudantes possam gerenciar seu tempo de tela com mais autonomia e mitigar os prejuízos à sua saúde mental.

## Tipo e alvo
Classificação: Impacto Geral (Coluna Alvo: Benéfico, Neutro, Negativo)
## Dataset
Link: https://www.kaggle.com/datasets/harishyadav0506/impact-of-social-media-on-life

Licença: CC0: Domínio Público

Linhas × Colunas: 4500x16

Dicionário das colunas de entrada:

  * Student_ID : id do aluno
  
  * Age: idade do aluno
  
  * Gender: Gênero do aluno
  
  * Academic_Level: Grau acadêmico do aluno
  
  * Primary_Platform: Redes sociais mais utilizadas (Instagram, TikTok, YouTube, Snapchat, X, Reddit, LinkedIn)
  
  * Daily_Usage_Hours: Tempo médio diário de uso ativo de telas em redes sociais, conforme relatado pelos próprios usuários (em horas)
 
  * Weekend_Extra_Hours: Aumento do tempo diário de uso de telas registrado nos fins de semana em comparação com os dias úteis
  
  * Device_Type: Dispositivo principal utilizado para o consumo de redes sociais (smartphone, laptop/PC, tablet)
  
  * Sleep_Duration_Hours: Duração média do sono
 
  * Sleep_Quality_Score: Avaliação subjetiva da qualidade do sono
  
  * Late_Night_Usage: Uso das redes durante a noite (SIM e NÃO)
 
  * Social_Comparison_Frequency: Frequência com que o aluno realiza comparações sociai (Ás vezes, Frequentimente, Nunca)
  
  * Perceived_Stress_Score: Pontuação de estresse notado a apartir das respostas.
 
  * Mental_Health_Index: Índice de Saúde Mental
  
  * Academic_Performance_GPA: Desempenho Acadêmico (GPA)

## Métrica e baseline

F1-Score Macro, pois avalia o desempenho do modelo em todas as categorias de impacto, atribuindo a mesma importância a cada uma.

### Baseline:

Classificador da classe majoritária, que prevê a categoria de Impacto Geral mais frequente. O resultado será calculado após a execução do modelo de referência no conjunto de teste.


## Esboço do fluxo

* Formulário: O usuário informa idade, nível acadêmico, tempo de uso das redes sociais, qualidade do sono, nível de estresse e outros dados relevantes.
* API: Recebe os dados preenchidos e utiliza o modelo de Machine Learning para prever o Impacto Geral das redes sociais.
* Resposta: O usuário visualiza a categoria de impacto prevista pelo modelo, ajudando-o a compreender a relação entre seus hábitos digitais e sua vida acadêmica.

## Ambiente

crianco e ativando ambiente virtual:
- python -m venv .venv

- .venv\Scripts\activate

- pip install pandas numpy matplotlib seaborn scikit-learn joblib ipykernel fastapi uvicorn streamlit

(
  *pandas e numpy*: manipulação dos dados.

 *matplotlib e seaborn*: gráficos da Entrega 2.

 *scikit-learn e joblib*: modelos, pipelines e exportação na Entrega 3.

 *ipykernel:* faz o notebook funcionar no VS Code.

 *fastapi, uvicorn e streamlit*: API e interface da Entrega 4.
)

criando o requeriments para que não precisem baixar novamente:

- pip freeze > requirements.txt

para instalar os requerimentos;

- pip install -r requirements.txt

## Tabela de Decisões de Pré-processamento

| Coluna | Tipo | Achado na EDA | Decisão | Onde |
| :--- | :--- | :--- | :--- | :--- |
| `Student_ID` | ID | Um identificador único por aluno, sem valor preditivo | Remover | `limpar(df)` |
| `Overall_Impact` | Alvo (nominal) | 3 classes desbalanceadas (81,8% Beneficial, 14,5% Neutral, 3,7% Negative) | Separar como `y` e aplicar `stratify=y` | antes do split |
| `Daily_Usage_Hours` | Numérica | Escala em horas; forte relação positiva com impacto negativo | Mediana + `StandardScaler` | pipeline |
| `Mental_Health_Index` | Numérica | Faixa de 32 a 98 (compatível com WHO-5); principal preditor positivo | Mediana + `StandardScaler` | pipeline |
| `Perceived_Stress_Score` | Numérica | Faixa de 0 a 40 (compatível com PSS-10); possui < 2% de valores nulos | Mediana + `StandardScaler` | pipeline |
| `Academic_Performance_GPA` | Numérica | Escala de 0.0 a 4.0 (muito menor que os índices psicológicos) | Mediana + `StandardScaler` | pipeline |
| `Sleep_Duration_Hours` | Numérica | Escala em horas; correlação inversa com uso diário e estresse | Mediana + `StandardScaler` | pipeline |
| `Sleep_Quality_Score` | Numérica / Ordinal | Escala discreta de 1 a 5 preservando ordem natural | Mediana + `StandardScaler` | pipeline |
| `Age` | Numérica | Faixa etária concentrada; sem colinearidade alta ($|r| < 0.90$) | Mediana + `StandardScaler` (mantida na E2) | pipeline |
| `Weekend_Extra_Hours` | Numérica | Escala em horas; sem redundância extrema ($|r| < 0.90$) | Mediana + `StandardScaler` (mantida na E2) | pipeline |
| `Primary_Platform` | Nominal | Variação clara de impacto negativo entre plataformas | Moda + `OneHotEncoder(handle_unknown="ignore")` | pipeline |
| `Gender` | Nominal | Categorias sem ordem intrínseca | Moda + `OneHotEncoder(handle_unknown="ignore")` | pipeline |
| `Academic_Level` | Nominal / Ordinal | Níveis de ensino (High School, Undergraduate, Postgraduate) | Moda + `OneHotEncoder(handle_unknown="ignore")` | pipeline |
| `Device_Type` | Nominal | Tipos de dispositivo de acesso sem ordem natural | Moda + `OneHotEncoder(handle_unknown="ignore")` | pipeline |
| `Late_Night_Usage` | Booleana / Nominal | Indicador binário de uso noturno | Moda + `OneHotEncoder(handle_unknown="ignore")` | pipeline |
| `Social_Comparison_Frequency` | Ordinal / Nominal | Frequência de comparação social em 5 níveis | Moda + `OneHotEncoder(handle_unknown="ignore")` | pipeline |