"""
ORBITAL AGRI INTEL — Sub GS 2026.1
Módulo 2: Visão Computacional
Classificação de cobertura do solo em imagens orbitais sintéticas

Classes detectadas (inspiradas no Landsat 8 / Sentinel-2):
  VEGETACAO_DENSA  → NDVI alto, tons verdes escuros
  VEGETACAO_BAIXA  → NDVI médio, verdes claros
  SOLO_EXPOSTO     → NDVI baixo, tons marrons/bege
  AGUA             → NIR baixo, tons azuis
  AREA_URBANA      → reflectância homogênea, cinzas
  QUEIMADA         → NDVI negativo, tons escuros
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from datetime import datetime

np.random.seed(42)

OUT_ASSETS = "assets"
OUT_VISION = "src/vision"
os.makedirs(OUT_ASSETS, exist_ok=True)
os.makedirs(OUT_VISION, exist_ok=True)

# ── Paleta de classes ──────────────────────────────────────────────────────────
CLASSES = {
    "VEGETACAO_DENSA":  {"id": 0, "cor": (34,  139, 34),  "label": "Vegetação Densa"},
    "VEGETACAO_BAIXA":  {"id": 1, "cor": (144, 238, 144), "label": "Vegetação Baixa"},
    "SOLO_EXPOSTO":     {"id": 2, "cor": (193, 154, 107), "label": "Solo Exposto"},
    "AGUA":             {"id": 3, "cor": (30,  144, 255), "label": "Água"},
    "AREA_URBANA":      {"id": 4, "cor": (169, 169, 169), "label": "Área Urbana"},
    "QUEIMADA":         {"id": 5, "cor": (60,  20,  10),  "label": "Queimada"},
}

CLASS_ID_TO_NAME = {v["id"]: k for k, v in CLASSES.items()}


# ─────────────────────────────────────────────────────────
# 1. GERAÇÃO DE IMAGEM ORBITAL SINTÉTICA
# ─────────────────────────────────────────────────────────

def gerar_imagem_orbital(tamanho: int = 128, seed: int = 42) -> np.ndarray:
    """
    Gera uma imagem orbital RGB sintética com padrões espaciais realistas.
    Cada pixel representa ~30m (resolução Landsat).
    """
    rng = np.random.default_rng(seed)
    img  = np.zeros((tamanho, tamanho, 3), dtype=np.uint8)
    mask = np.zeros((tamanho, tamanho), dtype=int)

    # Cria regiões com blur gaussiano para suavizar bordas
    from scipy.ndimage import gaussian_filter

    # Ruído base para cada classe
    noise = rng.random((tamanho, tamanho))
    noise = gaussian_filter(noise, sigma=12)

    # Zonas: vegetação densa no centro-norte, solo exposto sul, rio diagonal
    for y in range(tamanho):
        for x in range(tamanho):
            n = noise[y, x]

            # Rio diagonal
            dist_rio = abs(y - x * 0.6 - tamanho * 0.1) / tamanho
            if dist_rio < 0.06:
                mask[y, x] = CLASSES["AGUA"]["id"]
                img[y, x]  = CLASSES["AGUA"]["cor"]
                continue

            # Área urbana — canto inferior direito
            if y > tamanho * 0.72 and x > tamanho * 0.72:
                mask[y, x] = CLASSES["AREA_URBANA"]["id"]
                img[y, x]  = tuple(
                    np.clip(np.array(CLASSES["AREA_URBANA"]["cor"]) + rng.integers(-15, 15, 3), 0, 255)
                )
                continue

            # Queimada — região semiárida (noroeste)
            if y < tamanho * 0.3 and x < tamanho * 0.3 and n > 0.55:
                mask[y, x] = CLASSES["QUEIMADA"]["id"]
                img[y, x]  = tuple(
                    np.clip(np.array(CLASSES["QUEIMADA"]["cor"]) + rng.integers(-5, 20, 3), 0, 60)
                )
                continue

            # Solo exposto — sul
            if y > tamanho * 0.6 and n < 0.5:
                mask[y, x] = CLASSES["SOLO_EXPOSTO"]["id"]
                img[y, x]  = tuple(
                    np.clip(np.array(CLASSES["SOLO_EXPOSTO"]["cor"]) + rng.integers(-20, 20, 3), 80, 220)
                )
                continue

            # Vegetação densa — zona úmida
            if n > 0.55 and y < tamanho * 0.65:
                mask[y, x] = CLASSES["VEGETACAO_DENSA"]["id"]
                img[y, x]  = tuple(
                    np.clip(np.array(CLASSES["VEGETACAO_DENSA"]["cor"]) + rng.integers(-20, 20, 3), 0, 200)
                )
            else:
                mask[y, x] = CLASSES["VEGETACAO_BAIXA"]["id"]
                img[y, x]  = tuple(
                    np.clip(np.array(CLASSES["VEGETACAO_BAIXA"]["cor"]) + rng.integers(-20, 30, 3), 80, 255)
                )

    return img, mask


# ─────────────────────────────────────────────────────────
# 2. CLASSIFICADOR (por análise de bandas espectrais)
# ─────────────────────────────────────────────────────────

def simular_bandas(img_rgb: np.ndarray) -> dict:
    """
    Simula bandas espectrais a partir do RGB:
      NIR  ≈ canal G × fator (vegetação reflete muito no NIR)
      SWIR ≈ canal R × fator (solo/queimadas refletem SWIR)
      NDVI = (NIR - Red) / (NIR + Red)
    """
    R = img_rgb[:, :, 0].astype(float)
    G = img_rgb[:, :, 1].astype(float)
    B = img_rgb[:, :, 2].astype(float)

    NIR  = np.clip(G * 1.3 + np.random.normal(0, 5, G.shape), 0, 255)
    NDVI = (NIR - R) / (NIR + R + 1e-6)

    return {"R": R, "G": G, "B": B, "NIR": NIR, "NDVI": NDVI}


def classificar_pixel(r, g, b) -> str:
    """Regras espectrais simplificadas para classificação por pixel."""
    if b > 120 and b > r * 1.4 and b > g:
        return "AGUA"
    ndvi_proxy = (g - r) / (g + r + 1e-6)
    if ndvi_proxy > 0.25 and g > 80:
        return "VEGETACAO_DENSA"
    if ndvi_proxy > 0.05 and g > 100:
        return "VEGETACAO_BAIXA"
    if r > 140 and g > 100 and b < 120 and ndvi_proxy < 0.05:
        return "SOLO_EXPOSTO"
    if abs(r - g) < 20 and abs(g - b) < 20 and r > 100:
        return "AREA_URBANA"
    if r < 80 and g < 60 and b < 60:
        return "QUEIMADA"
    return "VEGETACAO_BAIXA"


def classificar_imagem(img_rgb: np.ndarray) -> np.ndarray:
    """Classifica cada pixel e retorna mapa de classes."""
    h, w = img_rgb.shape[:2]
    resultado = np.zeros((h, w, 3), dtype=np.uint8)
    contagem  = {k: 0 for k in CLASSES}

    for y in range(h):
        for x in range(w):
            r, g, b = img_rgb[y, x]
            classe = classificar_pixel(r, g, b)
            resultado[y, x] = CLASSES[classe]["cor"]
            contagem[classe] += 1

    return resultado, contagem


# ─────────────────────────────────────────────────────────
# 3. VISUALIZAÇÃO
# ─────────────────────────────────────────────────────────

def gerar_visualizacoes(img_rgb, img_classif, bandas, contagem, seed=42):
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    fig.patch.set_facecolor("#0d1117")
    for row in axes:
        for ax in row:
            ax.set_facecolor("#161b22")
            ax.axis("off")

    # 1. Imagem original
    axes[0, 0].imshow(img_rgb)
    axes[0, 0].set_title("Imagem Orbital (RGB Sintética)", color="white", fontsize=10)

    # 2. Classificação
    axes[0, 1].imshow(img_classif)
    axes[0, 1].set_title("Mapa de Cobertura (Classificação)", color="white", fontsize=10)
    legend = [Patch(color=np.array(v["cor"]) / 255, label=v["label"])
              for v in CLASSES.values()]
    axes[0, 1].legend(handles=legend, loc="lower right", fontsize=7,
                      facecolor="#0d1117", labelcolor="white", framealpha=0.8)

    # 3. NDVI
    ndvi_display = axes[0, 2].imshow(bandas["NDVI"], cmap="RdYlGn", vmin=-0.3, vmax=0.9)
    axes[0, 2].set_title("NDVI Calculado", color="white", fontsize=10)
    plt.colorbar(ndvi_display, ax=axes[0, 2], fraction=0.046)

    # 4. Banda NIR
    axes[1, 0].imshow(bandas["NIR"], cmap="inferno")
    axes[1, 0].set_title("Banda NIR (Infravermelho Próximo)", color="white", fontsize=10)

    # 5. Pizza de cobertura
    labels = [CLASSES[k]["label"] for k, v in contagem.items() if v > 0]
    sizes  = [v for v in contagem.values() if v > 0]
    cores  = [np.array(CLASSES[k]["cor"]) / 255 for k, v in contagem.items() if v > 0]
    axes[1, 1].axis("on")
    axes[1, 1].set_facecolor("#161b22")
    wedges, texts, autotexts = axes[1, 1].pie(
        sizes, labels=labels, autopct="%1.1f%%",
        colors=cores, textprops={"color": "white", "fontsize": 7},
        startangle=90,
    )
    axes[1, 1].set_title("Distribuição de Cobertura (%)", color="white", fontsize=10)

    # 6. Stats NDVI
    ax6 = axes[1, 2]
    ax6.axis("on")
    ax6.set_facecolor("#161b22")
    ndvi_flat = bandas["NDVI"].flatten()
    ax6.hist(ndvi_flat, bins=40, color="#4ade80", alpha=0.8, edgecolor="none")
    ax6.axvline(ndvi_flat.mean(), color="white", linestyle="--", lw=1.5,
                label=f"Média: {ndvi_flat.mean():.3f}")
    ax6.set_xlabel("NDVI", color="gray", fontsize=9)
    ax6.set_ylabel("Frequência", color="gray", fontsize=9)
    ax6.set_title("Histograma de NDVI", color="white", fontsize=10)
    ax6.tick_params(colors="gray")
    for sp in ax6.spines.values(): sp.set_color("#30363d")
    ax6.legend(facecolor="#0d1117", labelcolor="white", fontsize=8)

    fig.suptitle(
        f"ORBITAL AGRI INTEL — Análise de Imagem Orbital (Seed={seed})",
        color="white", fontsize=13, y=1.01,
    )
    plt.tight_layout()
    path = f"{OUT_ASSETS}/vision_analise.png"
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"✅ Visualização salva: {path}")
    return path


# ─────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n🛰️  ORBITAL AGRI INTEL — Visão Computacional")
    print("=" * 50)

    try:
        from scipy.ndimage import gaussian_filter
        print("✅ scipy disponível — usando geração avançada")
    except ImportError:
        print("⚠️  scipy não encontrado — usando fallback simples")
        # monkey-patch
        import types, sys
        scipy_mock = types.ModuleType("scipy")
        ndimage_mock = types.ModuleType("scipy.ndimage")
        ndimage_mock.gaussian_filter = lambda x, sigma: x
        scipy_mock.ndimage = ndimage_mock
        sys.modules["scipy"] = scipy_mock
        sys.modules["scipy.ndimage"] = ndimage_mock
        from scipy.ndimage import gaussian_filter

    print("\n📡 Gerando imagem orbital sintética...")
    img_rgb, mask_gt = gerar_imagem_orbital(tamanho=128, seed=42)
    np.save(f"{OUT_VISION}/imagem_orbital.npy", img_rgb)

    print("🔍 Calculando bandas espectrais...")
    bandas = simular_bandas(img_rgb)
    ndvi_med = bandas["NDVI"].mean()
    print(f"   NDVI médio da cena: {ndvi_med:.4f}")

    print("🤖 Classificando cobertura do solo (pixel a pixel)...")
    img_classif, contagem = classificar_imagem(img_rgb)
    total = sum(contagem.values())
    print("\n📊 Distribuição de cobertura:")
    for k, v in contagem.items():
        if v > 0:
            pct = v / total * 100
            print(f"   {CLASSES[k]['label']:22s}: {pct:5.1f}%  ({v} pixels)")

    print("\n🎨 Gerando visualizações...")
    gerar_visualizacoes(img_rgb, img_classif, bandas, contagem)

    print("\n✅ Visão computacional concluída!")
