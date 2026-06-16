"""
ORBITAL AGRI INTEL — Sub GS 2026.1
Dashboard Principal — Sistema Integrado de Monitoramento
por Dados de Satélite, IA e IoT

Execute: streamlit run dashboard.py
"""

import sys, os
ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import pickle
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st
import time
import sqlite3

# ─────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Orbital AgriIntel",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
  .badge-sat {background:#1a3a1a;color:#4ade80;padding:2px 10px;
              border-radius:20px;font-size:.75em;font-weight:700;}
  .kpi-dark {background:#0d1117;border:1px solid #21262d;border-radius:10px;
             padding:14px;text-align:center;}
  .alert-red {background:#2d0a0a;border-left:3px solid #ef4444;
              padding:10px 14px;border-radius:6px;margin:4px 0;}
  .alert-yel {background:#2d200a;border-left:3px solid #facc15;
              padding:10px 14px;border-radius:6px;margin:4px 0;}
  .alert-ok  {background:#0a2d0a;border-left:3px solid #4ade80;
              padding:10px 14px;border-radius:6px;margin:4px 0;}
  .stButton>button{background:#1a3a1a!important;color:#4ade80!important;
                   border:1px solid #2d6a4f!important;border-radius:8px!important;font-weight:600!important;}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────────
c1, c2 = st.columns([1, 8])
with c1: st.markdown("# 🛰️")
with c2:
    st.title("Orbital AgriIntel — Monitoramento por Satélite com IA")
    st.caption("Sub GS 2026.1 · FIAP · ML + Visão Computacional + IoT + Cloud AWS")
st.markdown("---")

# ─────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎛️ Controles")
    pagina = st.radio("Módulo:", [
        "🏠 Visão Geral",
        "🤖 Machine Learning",
        "🔭 Visão Computacional",
        "📡 IoT Estação de Solo",
        "☁️ Cloud AWS Alertas",
    ])
    st.markdown("---")
    st.markdown("**Configurações Globais**")
    regiao_sel  = st.selectbox("Região", ["Cerrado-MT","Semiárido-BA","Sul-RS","Amazônia-PA","Nordeste-PI"])
    cultura_sel = st.selectbox("Cultura", ["Soja","Milho","Trigo","Algodão","Arroz"])
    st.markdown("---")
    st.markdown("<small>🛰️ Orbital AgriIntel © 2026<br>FIAP — IA para Devs<br>Sub GS 2026.1</small>", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Carregando modelos de IA...")
def _load_models():
    try:
        with open("src/ml/model_produtividade.pkl","rb") as f: m1=pickle.load(f)
        with open("src/ml/model_risco_seca.pkl","rb") as f:   m2=pickle.load(f)
        with open("src/ml/label_encoders.pkl","rb") as f:      le=pickle.load(f)
        with open("src/ml/metricas.json","r") as f:            mt=json.load(f)
        return m1, m2, le, mt, True
    except:
        return None, None, None, {}, False


def _treinar():
    from src.ml.pipeline_ml import gerar_dataset, treinar
    df = gerar_dataset(800)
    df.to_csv("src/data/satellite_agri_data.csv", index=False)
    m  = treinar(df)
    _load_models.clear()
    return m


# ─────────────────────────────────────────────────────────
# PÁGINA: VISÃO GERAL
# ─────────────────────────────────────────────────────────
if pagina == "🏠 Visão Geral":
    st.subheader("🌍 Sistema de Monitoramento Agrícola por Satélite")

    modulos = [
        ("🤖", "Machine Learning", "RandomForest — Produtividade + Risco de Seca", "#1a3a1a", "#4ade80"),
        ("🔭", "Visão Computacional", "Classificação orbital de cobertura do solo", "#1a1a3a", "#60a5fa"),
        ("📡", "IoT / ESP32", "Estação de solo com 6 sensores em tempo real", "#2d1a0a", "#fb923c"),
        ("☁️", "Cloud AWS", "SNS + Lambda — Alertas inteligentes automáticos", "#1a1a2d", "#a78bfa"),
    ]
    cols = st.columns(4)
    for i, (icon, nome, desc, bg, cor) in enumerate(modulos):
        with cols[i]:
            st.markdown(f"""
            <div style="background:{bg};border:1px solid {cor}33;border-radius:12px;padding:16px;text-align:center;">
              <div style="font-size:2em">{icon}</div>
              <div style="font-weight:600;color:{cor};margin:6px 0">{nome}</div>
              <div style="font-size:.78em;color:#8b949e">{desc}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("🏗️ Arquitetura do Sistema")
    st.code("""
  ┌──────────────────────────────────────────────────────────────────┐
  │              ORBITAL AGRI INTEL — ARQUITETURA                   │
  ├───────────────┬──────────────────┬───────────────┬──────────────┤
  │ SATÉLITE (F1) │   VISÃO COMP(F2) │  IoT ESP32(F3)│ CLOUD AWS(F4)│
  │ NASA POWER    │ Classificação    │  DHT22/BMP280 │ SNS + Lambda │
  │ Landsat/MODIS │ Cobertura Solo   │  UV/Vento/UV  │ S3 + Sagemaker│
  └───────┬───────┴────────┬─────────┴───────┬───────┴──────┬───────┘
          │                │                 │              │
          └────────────────┴─────────────────┴──────────────┘
                                    │
                         ┌──────────▼──────────┐
                         │  PIPELINE ML (RF)   │
                         │  Produtividade +    │
                         │  Risco de Seca      │
                         └──────────┬──────────┘
                                    │
                         ┌──────────▼──────────┐
                         │  DASHBOARD STREAMLIT│
                         │  Alertas + Predição │
                         │  + Visão + IoT      │
                         └─────────────────────┘
""", language="text")

    m1, m2, le, mt, ok = _load_models()
    if not ok:
        st.warning("⚠️ Modelos não treinados. Clique abaixo para inicializar.")
        if st.button("🚀 Inicializar Sistema (treinar modelos + gerar dados)"):
            with st.spinner("Inicializando..."):
                try:
                    m = _treinar()
                    st.success(f"✅ Sistema inicializado! R²={m['regressao']['r2']}  Acc={m['classificacao']['accuracy']}")
                    st.rerun()
                except Exception as e:
                    st.error(f"Erro: {e}")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("R² Produtividade", mt.get("regressao",{}).get("r2","—"))
        c2.metric("Acc. Risco Seca",  mt.get("classificacao",{}).get("accuracy","—"))
        c3.metric("Amostras Treino",  mt.get("n_amostras","—"))
        c4.metric("Cross-Val R²",     mt.get("regressao",{}).get("cv_r2","—"))


# ─────────────────────────────────────────────────────────
# PÁGINA: MACHINE LEARNING
# ─────────────────────────────────────────────────────────
elif pagina == "🤖 Machine Learning":
    st.subheader("🤖 Machine Learning — Predição por Dados de Satélite")
    m1, m2, le, mt, ok = _load_models()

    if not ok:
        st.error("Modelos não encontrados. Vá em Visão Geral → Inicializar Sistema.")
    else:
        tab_pred, tab_metr, tab_graf = st.tabs(["🌾 Predição", "📊 Métricas", "📈 Gráficos"])

        with tab_pred:
            st.markdown("#### Insira os dados de sensoriamento remoto:")
            col1, col2 = st.columns(2)
            with col1:
                ndvi    = st.slider("NDVI (Índice Vegetação)", 0.0, 1.0, 0.65, 0.01)
                lst_c   = st.slider("LST — Temp. Superficial (°C)", 10.0, 45.0, 28.0)
                precip  = st.slider("Precipitação 30d (mm)", 0.0, 300.0, 80.0)
            with col2:
                umid    = st.slider("Umidade do Ar (%)", 20.0, 95.0, 65.0)
                rad     = st.slider("Radiação Solar (MJ/m²/dia)", 8.0, 30.0, 20.0)
                regiao_ml  = st.selectbox("Região", ["Cerrado-MT","Semiárido-BA","Sul-RS","Amazônia-PA","Nordeste-PI"], key="reg_ml")
                cultura_ml = st.selectbox("Cultura", ["Soja","Milho","Trigo","Algodão","Arroz"], key="cult_ml")

            if st.button("🔮 Prever"):
                try:
                    reg_enc  = le["regiao"].transform([regiao_ml])[0]
                    cult_enc = le["cultura"].transform([cultura_ml])[0]
                    X = np.array([[ndvi, lst_c, precip, umid, rad, reg_enc, cult_enc]])
                    prod  = max(0, m1.predict(X)[0])
                    risco = le["risco"].inverse_transform(m2.predict(X))[0]

                    r1, r2, r3 = st.columns(3)
                    r1.metric("🌾 Produtividade Estimada", f"{prod:.2f} ton/ha")
                    r2.metric("💧 Risco de Seca", risco)
                    r3.metric("📊 NDVI Informado", f"{ndvi:.2f}")

                    if risco == "Alto":
                        st.error("🚨 RISCO ALTO — Recomendação: Acionar irrigação emergencial e verificar imagens MODIS.")
                    elif risco == "Médio":
                        st.warning("⚠️ RISCO MÉDIO — Monitorar precipitação nas próximas 72h via satélite.")
                    else:
                        st.success("✅ RISCO BAIXO — Condições normais. Manter monitoramento padrão.")

                    # Mini gráfico sensibilidade
                    ndvi_range = np.linspace(0.1, 0.95, 80)
                    prods = [max(0, m1.predict(np.array([[n, lst_c, precip, umid, rad, reg_enc, cult_enc]]))[0])
                             for n in ndvi_range]
                    fig, ax = plt.subplots(figsize=(8,3))
                    fig.patch.set_facecolor("#0d1117"); ax.set_facecolor("#161b22")
                    ax.plot(ndvi_range, prods, color="#4ade80", lw=2)
                    ax.axvline(ndvi, color="white", linestyle="--", lw=1.2, label=f"NDVI atual={ndvi:.2f}")
                    ax.set_xlabel("NDVI", color="gray"); ax.set_ylabel("ton/ha", color="gray")
                    ax.set_title("Sensibilidade: Produtividade × NDVI", color="white")
                    ax.tick_params(colors="gray"); ax.legend(facecolor="#161b22", labelcolor="white")
                    for sp in ax.spines.values(): sp.set_color("#30363d")
                    st.pyplot(fig, use_container_width=True)
                    plt.close()
                except Exception as e:
                    st.error(f"Erro na predição: {e}")

        with tab_metr:
            st.markdown("#### Métricas de Validação dos Modelos")
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown("**Modelo 1 — Regressão (Produtividade)**")
                st.metric("R² Score",    mt["regressao"]["r2"])
                st.metric("MAE",         f"{mt['regressao']['mae']} ton/ha")
                st.metric("CV R² (5-fold)", mt["regressao"]["cv_r2"])
            with col_b:
                st.markdown("**Modelo 2 — Classificação (Risco de Seca)**")
                st.metric("Accuracy",    mt["classificacao"]["accuracy"])
                st.metric("CV Acc (5-fold)", mt["classificacao"]["cv_acc"])
                st.metric("Classes",     str(mt.get("classes_risco", ["Baixo","Médio","Alto"])))

        with tab_graf:
            if os.path.exists("assets/ml_resultados.png"):
                st.image("assets/ml_resultados.png", use_container_width=True,
                         caption="Scatter Real×Predito + Feature Importances")
            if os.path.exists("assets/ml_confusao.png"):
                st.image("assets/ml_confusao.png", use_container_width=True,
                         caption="Matriz de Confusão — Risco de Seca")
            if os.path.exists("assets/ndvi_risco.png"):
                st.image("assets/ndvi_risco.png", use_container_width=True,
                         caption="Distribuição de NDVI por Risco de Seca")

            if st.button("🔄 Retreinar Modelos"):
                with st.spinner("Retreinando..."):
                    try:
                        m = _treinar()
                        _load_models.clear()
                        st.success(f"✅ Modelos retreinados! R²={m['regressao']['r2']}")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Erro: {e}")


# ─────────────────────────────────────────────────────────
# PÁGINA: VISÃO COMPUTACIONAL
# ─────────────────────────────────────────────────────────
elif pagina == "🔭 Visão Computacional":
    st.subheader("🔭 Visão Computacional — Análise de Imagens Orbitais")

    try:
        from src.vision.visao_computacional import (
            gerar_imagem_orbital, simular_bandas,
            classificar_imagem, gerar_visualizacoes, CLASSES,
        )
        from scipy.ndimage import gaussian_filter
        SCIPY_OK = True
    except ImportError:
        from src.vision.visao_computacional import (
            gerar_imagem_orbital, simular_bandas,
            classificar_imagem, gerar_visualizacoes, CLASSES,
        )
        SCIPY_OK = False

    seed_val = st.slider("Seed da imagem orbital", 1, 99, 42)

    if st.button("📡 Gerar e Analisar Imagem Orbital"):
        with st.spinner("Simulando aquisição orbital + processamento..."):
            try:
                img_rgb, mask = gerar_imagem_orbital(tamanho=128, seed=seed_val)
                bandas = simular_bandas(img_rgb)
                img_classif, contagem = classificar_imagem(img_rgb)
                gerar_visualizacoes(img_rgb, img_classif, bandas, contagem, seed=seed_val)

                ndvi_med = float(bandas["NDVI"].mean())
                total = max(1, sum(contagem.values()))

                k1, k2, k3, k4 = st.columns(4)
                k1.metric("NDVI Médio da Cena", f"{ndvi_med:.4f}")
                k2.metric("Vegetação Total",
                          f"{(contagem['VEGETACAO_DENSA']+contagem['VEGETACAO_BAIXA'])/total*100:.1f}%")
                k3.metric("Área de Queimada",
                          f"{contagem['QUEIMADA']/total*100:.1f}%")
                k4.metric("Corpos d'Água",
                          f"{contagem['AGUA']/total*100:.1f}%")

                if os.path.exists("assets/vision_analise.png"):
                    st.image("assets/vision_analise.png", use_container_width=True,
                             caption="Análise orbital completa: RGB | Classificação | NDVI | NIR | Distribuição")

                if ndvi_med < 0.30:
                    st.error(f"🚨 NDVI crítico ({ndvi_med:.3f}) — Risco de degradação de cobertura vegetal!")
                elif contagem["QUEIMADA"] / total > 0.05:
                    st.warning(f"⚠️ {contagem['QUEIMADA']/total*100:.1f}% da área com indício de queimada!")
                else:
                    st.success(f"✅ Cobertura vegetal adequada. NDVI médio: {ndvi_med:.3f}")

            except Exception as e:
                st.error(f"Erro na visão computacional: {e}")
                st.info("Instale scipy: pip install scipy")

    if os.path.exists("assets/vision_analise.png"):
        st.image("assets/vision_analise.png", use_container_width=True,
                 caption="Última análise orbital gerada")


# ─────────────────────────────────────────────────────────
# PÁGINA: IoT
# ─────────────────────────────────────────────────────────
elif pagina == "📡 IoT Estação de Solo":
    st.subheader("📡 IoT — Estação de Solo ESP32 em Tempo Real")

    try:
        from src.iot.estacao_iot import (
            EstacaoSoloESP32, inicializar_banco,
            buscar_ultimas_leituras, buscar_alertas,
        )
        inicializar_banco()

        freq = st.sidebar.slider("Frequência (s)", 0.3, 3.0, 0.8)
        ativo = st.sidebar.checkbox("▶️ Transmissão Ativa", value=True)

        if "estacao" not in st.session_state:
            st.session_state.estacao = EstacaoSoloESP32(lat=-15.789, lon=-47.929, altitude_m=1172)
            st.session_state.hist_iot = []

        kpi_row   = st.empty()
        graf_area = st.empty()
        tab_area  = st.empty()
        alert_area= st.empty()

        while ativo:
            L = st.session_state.estacao.leitura_completa()
            st.session_state.estacao.salvar_leitura_banco(L)
            st.session_state.hist_iot.append(L)
            hist = st.session_state.hist_iot[-30:]

            with kpi_row.container():
                k1,k2,k3,k4,k5,k6 = st.columns(6)
                k1.metric("🌡️ Temp",    f"{L['TEMP_C']}°C")
                k2.metric("💧 Umid",    f"{L['UMID_AR_PCT']}%")
                k3.metric("📊 Pressão", f"{L['PRESSAO_HPA']} hPa")
                k4.metric("☀️ UV",      f"{L['INDICE_UV']}")
                k5.metric("🌬️ Vento",   f"{L['VENTO_KMH']} km/h")
                k6.metric("🌧️ Chuva",   f"{L['CHUVA_MM']} mm")

            if len(hist) > 1:
                df_h = pd.DataFrame(hist)
                with graf_area.container():
                    st.line_chart(df_h[["TEMP_C","UMID_AR_PCT"]].rename(
                        columns={"TEMP_C":"Temperatura (°C)","UMID_AR_PCT":"Umidade (%)"}))

            with tab_area.container():
                leituras_db = buscar_ultimas_leituras(10)
                if leituras_db:
                    st.dataframe(pd.DataFrame(leituras_db).drop(columns=["ID"],errors="ignore"),
                                use_container_width=True, height=180)

            with alert_area.container():
                alertas_db = buscar_alertas(5)
                if alertas_db:
                    st.markdown("#### 🚨 Últimos Alertas da Estação")
                    for a in alertas_db[:3]:
                        sev  = a.get("SEVERIDADE","MÉDIA")
                        cls  = "alert-red" if sev=="ALTA" else "alert-yel"
                        st.markdown(
                            f'<div class="{cls}"><b>[{sev}] {a["TIPO"]}</b><br>{a["MENSAGEM"]}</div>',
                            unsafe_allow_html=True,
                        )

            if L["STATUS_ALERTA"] == "ALERTA":
                try:
                    from src.cloud.servico_aws import alerta_iot
                    for tipo, msg, sev in L["ALERTAS"]:
                        alerta_iot(tipo, L.get("TEMP_C"), msg, sev)
                except:
                    pass

            time.sleep(freq)

    except Exception as e:
        st.error(f"Erro no módulo IoT: {e}")


# ─────────────────────────────────────────────────────────
# PÁGINA: CLOUD AWS
# ─────────────────────────────────────────────────────────
elif pagina == "☁️ Cloud AWS Alertas":
    st.subheader("☁️ Cloud AWS — Serviço de Alertas com SNS + Lambda")

    try:
        from src.cloud.servico_aws import (
            alerta_ndvi_critico, alerta_risco_seca,
            alerta_queimada, alerta_iot, MODO_SIMULADO, AWS_REGION,
        )

        if MODO_SIMULADO:
            st.info("ℹ️ Modo simulado ativo. Configure `SNS_TOPIC_ARN` nas variáveis de ambiente para usar AWS real.")
        else:
            st.success(f"✅ AWS SNS conectado! Região: {AWS_REGION}")

        st.markdown("---")
        tipo_alerta = st.selectbox("Tipo de Alerta", [
            "🌿 NDVI Crítico",
            "💧 Risco de Seca Alto",
            "🔥 Queimada Detectada",
            "📡 Estação de Solo",
        ])

        col_f, col_b = st.columns([3,1])
        with col_f:
            if "NDVI" in tipo_alerta:
                ndvi_v = st.slider("NDVI detectado", 0.0, 0.5, 0.18)
                reg_v  = st.selectbox("Região", ["Cerrado-MT","Semiárido-BA"], key="r_ndvi")
            elif "Seca" in tipo_alerta:
                reg_s    = st.selectbox("Região", ["Cerrado-MT","Semiárido-BA"], key="r_seca")
                cult_s   = st.selectbox("Cultura", ["Soja","Milho"], key="c_seca")
                precip_s = st.slider("Precipitação (mm)", 0.0, 60.0, 22.0)
                lst_s    = st.slider("LST (°C)", 25.0, 45.0, 38.5)
                prod_s   = st.slider("Produtividade (ton/ha)", 0.5, 4.0, 1.8)
            elif "Queimada" in tipo_alerta:
                lat_q  = st.number_input("Latitude",  value=-12.5)
                lon_q  = st.number_input("Longitude", value=-49.3)
                area_q = st.number_input("Área (ha)", value=450.0)
                conf_q = st.slider("Confiança (%)", 70, 99, 93) / 100
            else:
                tipo_iot = st.text_input("Tipo sensor", value="ONDA_CALOR")
                val_iot  = st.text_input("Valor",       value="41.2°C")
                msg_iot  = st.text_area("Mensagem",
                           value="Temperatura crítica. Risco de estresse térmico nas culturas.")
                sev_iot  = st.selectbox("Severidade", ["ALTA","MÉDIA","BAIXA"])

        with col_b:
            st.markdown("<br><br><br>", unsafe_allow_html=True)
            if st.button("📤 Disparar Alerta"):
                with st.spinner("Enviando..."):
                    if "NDVI" in tipo_alerta:
                        res = alerta_ndvi_critico(ndvi_v, reg_v)
                    elif "Seca" in tipo_alerta:
                        res = alerta_risco_seca(reg_s, cult_s, precip_s, lst_s, prod_s)
                    elif "Queimada" in tipo_alerta:
                        res = alerta_queimada(lat_q, lon_q, area_q, conf_q)
                    else:
                        res = alerta_iot(tipo_iot, val_iot, msg_iot, sev_iot)

                st.markdown("#### Conteúdo do Alerta Gerado")
                st.code(res.get("mensagem",""), language="text")
                st.info(f"Status: **{res.get('status','SIMULADO')}**")

        st.markdown("---")
        st.markdown("#### ☁️ Arquitetura AWS do Projeto")
        st.code("""
  ┌─────────────────────────────────────────────────────┐
  │              ORBITAL AGRI INTEL — AWS               │
  │                                                     │
  │  IoT Ground Station (ESP32)                         │
  │       │                                             │
  │       ▼                                             │
  │  AWS IoT Core ──► DynamoDB ──► Lambda (Trigger)     │
  │                                    │                │
  │  Dashboard Streamlit               │                │
  │       │                            ▼                │
  │       └──────────────────► AWS SNS Topic            │
  │                             │        │              │
  │                             ▼        ▼              │
  │                           Email     SMS             │
  │  AWS S3 (Imagens Orbitais)                         │
  │  AWS SageMaker (Modelo RF em produção)             │
  │  Região: sa-east-1 (São Paulo)                     │
  └─────────────────────────────────────────────────────┘
        """, language="text")

    except Exception as e:
        st.error(f"Erro: {e}")
