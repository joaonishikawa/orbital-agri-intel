"""
ORBITAL AGRI INTEL — Sub GS 2026.1
Módulo 1: Pipeline de Machine Learning
Previsão de produtividade agrícola com dados sintéticos de satélite (NASA POWER-like)

Modelos treinados:
  1. RandomForestRegressor  → Produtividade (ton/ha)
  2. RandomForestClassifier → Risco de Seca (Baixo / Médio / Alto)
"""

import os
import json
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    r2_score, mean_absolute_error,
    classification_report, confusion_matrix,
    ConfusionMatrixDisplay,
)
from sklearn.preprocessing import LabelEncoder

SEED = 42
np.random.seed(SEED)

REGIOES = ["Cerrado-MT", "Semiárido-BA", "Sul-RS", "Amazônia-PA", "Nordeste-PI"]
CULTURAS = ["Soja", "Milho", "Trigo", "Algodão", "Arroz"]

OUT_DATA    = "src/data"
OUT_MODELS  = "src/ml"
OUT_ASSETS  = "assets"
for d in [OUT_DATA, OUT_MODELS, OUT_ASSETS]:
    os.makedirs(d, exist_ok=True)


# ─────────────────────────────────────────────────────────
# 1. GERAÇÃO DO DATASET SINTÉTICO (simula dados NASA POWER)
# ─────────────────────────────────────────────────────────

def gerar_dataset(n: int = 800) -> pd.DataFrame:
    """
    Features simulando saídas de satélite (NASA POWER / Landsat):
      - NDVI          : índice de vegetação (0.0 – 1.0)
      - LST_C         : temperatura superficial (°C)
      - Precipitacao  : chuva acumulada 30 dias (mm)
      - Umidade_Ar    : umidade relativa do ar (%)
      - Radiacao_MJ   : radiação solar (MJ/m²/dia)
      - Regiao        : bioma/região brasileira
      - Cultura       : cultura plantada
    """
    regioes  = np.random.choice(REGIOES,  n)
    culturas = np.random.choice(CULTURAS, n)

    ndvi       = np.clip(np.random.beta(4, 2, n), 0.1, 0.98)
    lst_c      = np.random.uniform(18, 42, n)
    precip     = np.random.exponential(80, n)
    umid_ar    = np.random.uniform(30, 95, n)
    radiacao   = np.random.uniform(10, 28, n)

    # Produtividade: regra agronômica com ruído
    prod = (
        ndvi * 5.5
        + np.log1p(precip) * 0.4
        + (umid_ar - 50) * 0.03
        - np.maximum(0, lst_c - 35) * 0.15
        + radiacao * 0.05
        + np.random.normal(0, 0.4, n)
    )
    prod = np.clip(prod, 0.5, 8.5)

    # Risco de seca
    deficit_hidrico = np.maximum(0, 60 - precip) + np.maximum(0, lst_c - 32) * 2
    risco = pd.cut(
        deficit_hidrico,
        bins=[-np.inf, 20, 60, np.inf],
        labels=["Baixo", "Médio", "Alto"],
    )

    df = pd.DataFrame({
        "NDVI":            np.round(ndvi, 4),
        "LST_C":           np.round(lst_c, 2),
        "Precipitacao_mm": np.round(precip, 2),
        "Umidade_Ar_pct":  np.round(umid_ar, 2),
        "Radiacao_MJ":     np.round(radiacao, 2),
        "Regiao":          regioes,
        "Cultura":         culturas,
        "Produtividade_ton_ha": np.round(prod, 3),
        "Risco_Seca":      risco.astype(str),
    })
    return df


# ─────────────────────────────────────────────────────────
# 2. PRÉ-PROCESSAMENTO
# ─────────────────────────────────────────────────────────

def preprocessar(df: pd.DataFrame):
    df = df.copy()
    le_reg  = LabelEncoder()
    le_cult = LabelEncoder()
    df["Regiao_enc"]  = le_reg.fit_transform(df["Regiao"])
    df["Cultura_enc"] = le_cult.fit_transform(df["Cultura"])

    FEATURES = ["NDVI","LST_C","Precipitacao_mm","Umidade_Ar_pct",
                "Radiacao_MJ","Regiao_enc","Cultura_enc"]
    X = df[FEATURES].values
    y_reg  = df["Produtividade_ton_ha"].values
    y_clf  = df["Risco_Seca"].values

    le_risco = LabelEncoder()
    y_clf_enc = le_risco.fit_transform(y_clf)

    return X, y_reg, y_clf_enc, le_reg, le_cult, le_risco, FEATURES


# ─────────────────────────────────────────────────────────
# 3. TREINAMENTO
# ─────────────────────────────────────────────────────────

def treinar(df: pd.DataFrame) -> dict:
    X, y_reg, y_clf, le_reg, le_cult, le_risco, features = preprocessar(df)

    Xtr, Xte, yr_tr, yr_te = train_test_split(X, y_reg,  test_size=0.2, random_state=SEED)
    _,   _,   yc_tr, yc_te = train_test_split(X, y_clf,  test_size=0.2, random_state=SEED)

    # Modelo 1 — Regressão
    rf_reg = RandomForestRegressor(n_estimators=150, max_depth=10, random_state=SEED)
    rf_reg.fit(Xtr, yr_tr)
    pred_reg = rf_reg.predict(Xte)
    r2   = r2_score(yr_te, pred_reg)
    mae  = mean_absolute_error(yr_te, pred_reg)
    cv_r2 = cross_val_score(rf_reg, X, y_reg, cv=5, scoring="r2").mean()

    # Modelo 2 — Classificação
    rf_clf = RandomForestClassifier(n_estimators=150, max_depth=10, random_state=SEED)
    rf_clf.fit(Xtr, yc_tr)
    pred_clf = rf_clf.predict(Xte)
    acc  = (pred_clf == yc_te).mean()
    cv_acc = cross_val_score(rf_clf, X, y_clf, cv=5, scoring="accuracy").mean()

    metricas = {
        "regressao": {"r2": round(r2, 4), "mae": round(mae, 4), "cv_r2": round(cv_r2, 4)},
        "classificacao": {"accuracy": round(acc, 4), "cv_acc": round(cv_acc, 4)},
        "n_amostras": len(df),
        "features": features,
        "classes_risco": list(le_risco.classes_),
    }

    # Salva modelos
    with open(f"{OUT_MODELS}/model_produtividade.pkl", "wb") as f:
        pickle.dump(rf_reg, f)
    with open(f"{OUT_MODELS}/model_risco_seca.pkl", "wb") as f:
        pickle.dump(rf_clf, f)
    with open(f"{OUT_MODELS}/label_encoders.pkl", "wb") as f:
        pickle.dump({"regiao": le_reg, "cultura": le_cult, "risco": le_risco}, f)
    with open(f"{OUT_MODELS}/metricas.json", "w") as f:
        json.dump(metricas, f, indent=2, ensure_ascii=False)

    # ── Gráfico 1: Scatter real vs predito
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.patch.set_facecolor("#0d1117")
    for ax in axes:
        ax.set_facecolor("#161b22")

    ax1 = axes[0]
    ax1.scatter(yr_te, pred_reg, alpha=0.55, color="#4ade80", s=25, edgecolors="none")
    lims = [min(yr_te.min(), pred_reg.min()), max(yr_te.max(), pred_reg.max())]
    ax1.plot(lims, lims, "w--", lw=1.2, alpha=0.6)
    ax1.set_xlabel("Produtividade Real (ton/ha)", color="white", fontsize=10)
    ax1.set_ylabel("Produtividade Prevista (ton/ha)", color="white", fontsize=10)
    ax1.set_title(f"Modelo Regressão  |  R²={r2:.3f}  MAE={mae:.3f}", color="white", fontsize=11)
    ax1.tick_params(colors="gray")
    for sp in ax1.spines.values(): sp.set_color("#30363d")

    # ── Gráfico 2: Feature Importances
    ax2 = axes[1]
    importances = rf_reg.feature_importances_
    idx = np.argsort(importances)
    colors_fi = ["#4ade80" if importances[i] > 0.12 else "#60a5fa" for i in idx]
    ax2.barh([features[i] for i in idx], importances[idx], color=colors_fi)
    ax2.set_xlabel("Importância", color="white", fontsize=10)
    ax2.set_title("Importância das Features (Produtividade)", color="white", fontsize=11)
    ax2.tick_params(colors="gray")
    for sp in ax2.spines.values(): sp.set_color("#30363d")

    plt.tight_layout()
    plt.savefig(f"{OUT_ASSETS}/ml_resultados.png", dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()

    # ── Gráfico 3: Matriz de Confusão
    fig2, ax3 = plt.subplots(figsize=(6, 5))
    fig2.patch.set_facecolor("#0d1117")
    ax3.set_facecolor("#161b22")
    cm = confusion_matrix(yc_te, pred_clf)
    disp = ConfusionMatrixDisplay(cm, display_labels=le_risco.classes_)
    disp.plot(ax=ax3, cmap="Greens", colorbar=False)
    ax3.set_title(f"Matriz de Confusão — Risco de Seca  (Acc={acc:.3f})",
                  color="white", fontsize=11)
    ax3.tick_params(colors="gray")
    plt.tight_layout()
    plt.savefig(f"{OUT_ASSETS}/ml_confusao.png", dpi=150, bbox_inches="tight",
                facecolor=fig2.get_facecolor())
    plt.close()

    # ── Gráfico 4: Distribuição NDVI por Risco
    fig3, ax4 = plt.subplots(figsize=(8, 4))
    fig3.patch.set_facecolor("#0d1117")
    ax4.set_facecolor("#161b22")
    cores = {"Baixo": "#4ade80", "Médio": "#facc15", "Alto": "#f87171"}
    for risco_label, cor in cores.items():
        sub = df[df["Risco_Seca"] == risco_label]["NDVI"]
        ax4.hist(sub, bins=25, alpha=0.7, color=cor, label=risco_label, edgecolor="none")
    ax4.set_xlabel("NDVI (Índice de Vegetação)", color="white", fontsize=10)
    ax4.set_ylabel("Frequência", color="white", fontsize=10)
    ax4.set_title("Distribuição de NDVI por Nível de Risco de Seca", color="white", fontsize=11)
    ax4.tick_params(colors="gray")
    for sp in ax4.spines.values(): sp.set_color("#30363d")
    leg = ax4.legend(facecolor="#161b22", labelcolor="white")
    plt.tight_layout()
    plt.savefig(f"{OUT_ASSETS}/ndvi_risco.png", dpi=150, bbox_inches="tight",
                facecolor=fig3.get_facecolor())
    plt.close()

    return metricas


# ─────────────────────────────────────────────────────────
# 4. PREDIÇÃO INDIVIDUAL
# ─────────────────────────────────────────────────────────

def prever(ndvi, lst_c, precip, umid_ar, radiacao, regiao="Cerrado-MT", cultura="Soja"):
    with open(f"{OUT_MODELS}/label_encoders.pkl", "rb") as f:
        les = pickle.load(f)
    with open(f"{OUT_MODELS}/model_produtividade.pkl", "rb") as f:
        m_reg = pickle.load(f)
    with open(f"{OUT_MODELS}/model_risco_seca.pkl", "rb") as f:
        m_clf = pickle.load(f)

    reg_enc  = les["regiao"].transform([regiao])[0]
    cult_enc = les["cultura"].transform([cultura])[0]
    X = np.array([[ndvi, lst_c, precip, umid_ar, radiacao, reg_enc, cult_enc]])

    prod  = m_reg.predict(X)[0]
    risco = les["risco"].inverse_transform(m_clf.predict(X))[0]
    return round(prod, 3), risco


# ─────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n🛰️  ORBITAL AGRI INTEL — Pipeline ML")
    print("=" * 50)
    df = gerar_dataset(800)
    df.to_csv(f"{OUT_DATA}/satellite_agri_data.csv", index=False)
    print(f"✅ Dataset gerado: {len(df)} amostras → {OUT_DATA}/satellite_agri_data.csv")

    print("\n🤖 Treinando modelos...")
    m = treinar(df)
    print(f"\n📊 Métricas:")
    print(f"   Regressão  — R²={m['regressao']['r2']}  MAE={m['regressao']['mae']}  CV-R²={m['regressao']['cv_r2']}")
    print(f"   Classificação — Accuracy={m['classificacao']['accuracy']}  CV-Acc={m['classificacao']['cv_acc']}")

    prod, risco = prever(0.72, 29, 95, 68, 20.5)
    print(f"\n🌾 Predição de exemplo:")
    print(f"   NDVI=0.72, LST=29°C, Chuva=95mm, Umid=68%, Rad=20.5 MJ")
    print(f"   → Produtividade: {prod} ton/ha  |  Risco Seca: {risco}")
    print(f"\n✅ Gráficos salvos em {OUT_ASSETS}/")
    print("✅ Modelos salvos em src/ml/")
