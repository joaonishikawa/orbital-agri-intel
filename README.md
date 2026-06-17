# 🛰️ Orbital AgriIntel
## Monitoramento Agrícola por Satélite com Inteligência Artificial

> **Sub Global Solution 2026.1 — FIAP · Curso de IA para Devs**
> Aluno: João Pedro Nishikawa Alves | RM: 562376

---

## 🎥 Vídeo Demonstrativo

📺 **[Assistir no YouTube (não listado)](https://youtu.be/rbPvzvW4lBk)**

---

## 🚀 Sobre o Projeto

O **Orbital AgriIntel** é uma plataforma de monitoramento agrícola inteligente que integra dados de satélite, Machine Learning, Visão Computacional, IoT e Cloud AWS para responder à pergunta central da Sub GS 2026.1:

> *"Como a Inteligência Artificial e as tecnologias digitais podem transformar a nova economia espacial e gerar impacto positivo na Terra?"*

**Resposta aplicada:** usando dados de satélites como NASA POWER, Landsat e Sentinel-2 para prever produtividade agrícola, detectar riscos de seca e queimadas em tempo real, e disparar alertas automáticos para produtores rurais via AWS SNS.

---

## 🏗️ Arquitetura

```
┌───────────────────────────────────────────────────────────────┐
│                ORBITAL AGRI INTEL — ARQUITETURA               │
├───────────────┬──────────────────┬───────────────┬────────────┤
│ SATÉLITE (M1) │ VISÃO COMP. (M2) │ IoT ESP32 (M3)│ CLOUD (M4) │
│ NASA POWER    │ Classif. Solo    │ DHT22/BMP280  │ SNS+Lambda │
│ Landsat/MODIS │ NDVI/NIR/RGB     │ UV/Vento/Chuva│ S3/Sagemaker│
└───────┬───────┴────────┬─────────┴───────┬───────┴──────┬─────┘
        └────────────────┴─────────────────┴──────────────┘
                                  │
                       ┌──────────▼──────────┐
                       │  RANDOM FOREST ML   │
                       │  Produtividade +    │
                       │  Risco de Seca      │
                       └──────────┬──────────┘
                                  │
                       ┌──────────▼──────────┐
                       │ DASHBOARD STREAMLIT │
                       │  Alertas + Predição │
                       └─────────────────────┘
```

---

## 📦 Estrutura do Repositório

```
orbital-agri-intel/
├── dashboard.py                   ← Ponto de entrada (streamlit run)
├── requirements.txt
├── README.md
│
├── src/
│   ├── ml/
│   │   ├── pipeline_ml.py         ← Dataset + treino + gráficos
│   │   ├── model_produtividade.pkl← Modelo RandomForest Regressão
│   │   ├── model_risco_seca.pkl   ← Modelo RandomForest Classificação
│   │   ├── label_encoders.pkl     ← Encoders das variáveis categóricas
│   │   └── metricas.json          ← R², MAE, Accuracy, CV scores
│   │
│   ├── vision/
│   │   └── visao_computacional.py ← Classificação de cobertura orbital
│   │
│   ├── iot/
│   │   └── estacao_iot.py         ← Simulador ESP32 + banco SQLite
│   │
│   ├── cloud/
│   │   └── servico_aws.py         ← SNS + Lambda handler
│   │
│   └── data/
│       ├── satellite_agri_data.csv← Dataset principal (800 amostras)
│       └── estacao_solo.db        ← Banco SQLite da estação IoT
│
└── assets/
    ├── ml_resultados.png          ← Scatter real×predito + importâncias
    ├── ml_confusao.png            ← Matriz de confusão classificador
    ├── ndvi_risco.png             ← Histograma NDVI por risco de seca
    └── vision_analise.png         ← Painel orbital completo
```

---

## ⚙️ Como Executar

### 1. Clonar e instalar
```bash
git clone https://github.com/joaonishikawa/orbital-agri-intel
cd orbital-agri-intel
pip install -r requirements.txt
```

### 2. Gerar dados e treinar modelos
```bash
python src/ml/pipeline_ml.py
python src/vision/visao_computacional.py
python src/iot/estacao_iot.py
```

### 3. Subir o dashboard
```bash
streamlit run dashboard.py
```

---

## 🖥️ Módulos — Execução Individual

| Módulo | Comando | O que faz |
|--------|---------|-----------|
| ML Pipeline | `python src/ml/pipeline_ml.py` | Gera dataset, treina 2 modelos RF, salva .pkl e gráficos |
| Visão Comp. | `python src/vision/visao_computacional.py` | Gera imagem orbital + classifica cobertura do solo |
| IoT / ESP32 | `python src/iot/estacao_iot.py` | Roda 10 ciclos de leitura dos 6 sensores simulados |
| Cloud AWS | `python src/cloud/servico_aws.py` | Testa 4 tipos de alertas SNS (simulado ou real) |
| Dashboard | `streamlit run dashboard.py` | Painel integrado com todas as funcionalidades |

---

## 🤖 Modelos de Machine Learning

### Modelo 1 — RandomForestRegressor (Produtividade Agrícola)
- **Variável alvo:** Produtividade em ton/ha
- **Features:** NDVI, LST (°C), Precipitação (mm), Umidade do Ar (%), Radiação Solar (MJ/m²/dia), Região, Cultura
- **Métricas:** R² ≈ 0.80 | MAE ≈ 0.40 ton/ha | CV-R² ≈ 0.83

### Modelo 2 — RandomForestClassifier (Risco de Seca)
- **Variável alvo:** Baixo / Médio / Alto
- **Métricas:** Accuracy ≈ 0.93 | CV-Accuracy ≈ 0.96

---

## 🔭 Visão Computacional

Classificação de cobertura do solo em imagens orbitais sintéticas (resolução ~30m, equivalente Landsat):

| Classe | Descrição |
|--------|-----------|
| VEGETACAO_DENSA | NDVI alto, tons verdes escuros |
| VEGETACAO_BAIXA | NDVI médio, verdes claros |
| SOLO_EXPOSTO | NDVI baixo, tons marrons |
| AGUA | NIR baixo, tons azuis |
| AREA_URBANA | Reflectância homogênea, cinzas |
| QUEIMADA | NDVI negativo, tons escuros |

---

## 📡 IoT — Estação de Solo ESP32

Sensores simulados:
- **DHT22** → Temperatura (°C) e Umidade do Ar (%)
- **BMP280** → Pressão Atmosférica (hPa) / Altitude
- **Sensor UV** → Índice UV (proxy Radiação Solar)
- **LDR** → Luminosidade (proxy nebulosidade)
- **Anemômetro** → Velocidade do Vento (km/h)
- **Pluviômetro** → Precipitação acumulada (mm)

Alertas automáticos: Onda de Calor, Seca do Ar, Vento Forte, Chuva Intensa, UV Extremo.

---

## ☁️ Cloud AWS

**Serviços utilizados:**
- **AWS SNS** — Mensageria (Email + SMS para produtores)
- **AWS Lambda** — Trigger automático ao receber nova leitura IoT
- **AWS S3** — Armazenamento de imagens orbitais
- **AWS SageMaker** — Deploy do modelo RF em produção (referenciado)
- **Região:** sa-east-1 (São Paulo)

---

## 🛰️ Conexão com a Economia Espacial

| Tecnologia Espacial | Aplicação no Projeto |
|---------------------|----------------------|
| NASA POWER API | Base dos dados climáticos sintéticos (NDVI, LST, Precipitação) |
| Landsat 8 / Sentinel-2 | Referência para resolução espacial e bandas espectrais |
| MODIS (Terra/Aqua) | Referência para temperatura superficial (LST) |
| INPE BDQueimadas | Referência para detecção de queimadas |

---

## 👤 Autoria

| Campo | Informação |
|-------|------------|
| Nome | João Pedro Nishikawa Alves |
| RM | 562376 |
| Curso | IA para Devs — FIAP 2026 |
| Atividade | Sub Global Solution 2026.1 |

---

📺 **[Vídeo Demonstrativo — YouTube (não listado)](https://youtu.be/rbPvzvW4lBk)**
