"""
ORBITAL AGRI INTEL — Sub GS 2026.1
Módulo 3: IoT / ESP32 — Estação de Solo Inteligente
Simula sensores de uma estação de monitoramento em terra
que complementa os dados de satélite com leituras locais.

Sensores simulados:
  - DHT22        → Temperatura e Umidade do Ar
  - BMP280       → Pressão Atmosférica / Altitude
  - UV Sensor    → Índice UV (Proxy Radiação Solar)
  - LDR          → Luminosidade (proxy nebulosidade)
  - Anemômetro   → Velocidade do Vento (analógico)
  - Pluviômetro  → Precipitação acumulada
"""

import os
import time
import json
import sqlite3
import numpy as np
from datetime import datetime

SEED = 42
np.random.seed(SEED)

OUT_DATA = "src/data"
DB_PATH  = f"{OUT_DATA}/estacao_solo.db"
os.makedirs(OUT_DATA, exist_ok=True)


# ─────────────────────────────────────────────────────────
# BANCO DE DADOS (SQLite — substituto portável do Oracle/Cloud)
# ─────────────────────────────────────────────────────────

def inicializar_banco():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS LEITURAS_ESTACAO (
            ID          INTEGER PRIMARY KEY AUTOINCREMENT,
            TIMESTAMP   TEXT    NOT NULL,
            TEMP_C      REAL,
            UMID_AR_PCT REAL,
            PRESSAO_HPA REAL,
            INDICE_UV   REAL,
            LUMINOSI    INTEGER,
            VENTO_KMH   REAL,
            CHUVA_MM    REAL,
            STATUS_ALERTA TEXT DEFAULT 'NORMAL'
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS ALERTAS_ESTACAO (
            ID          INTEGER PRIMARY KEY AUTOINCREMENT,
            TIMESTAMP   TEXT    NOT NULL,
            TIPO        TEXT    NOT NULL,
            MENSAGEM    TEXT    NOT NULL,
            SEVERIDADE  TEXT    DEFAULT 'MÉDIA'
        )
    """)
    conn.commit()
    conn.close()


# ─────────────────────────────────────────────────────────
# CLASSE: ESTAÇÃO DE SOLO ESP32
# ─────────────────────────────────────────────────────────

class EstacaoSoloESP32:
    """
    Simula o firmware do ESP32 em Python.
    Mantém estado interno flutuante para simular variação real.
    """

    LIMITES_ALERTA = {
        "TEMP_C":     (5.0, 40.0),
        "UMID_AR_PCT":(15.0, 95.0),
        "VENTO_KMH":  (0.0, 60.0),
        "CHUVA_MM":   (0.0, 80.0),
        "INDICE_UV":  (0.0, 11.0),
    }

    def __init__(self, lat=-15.5, lon=-47.9, altitude_m=1100):
        self.lat        = lat
        self.lon        = lon
        self.altitude   = altitude_m
        self._temp      = 25.0
        self._umid      = 65.0
        self._vento     = 8.0
        self._pressao   = 1013.25 - (altitude_m / 8.5)  # aprox. altitude correction
        self._ciclo     = 0
        self._chuva_acc = 0.0

    def _ler_dht22(self):
        """Simula sensor de temperatura e umidade."""
        self._temp += np.random.uniform(-0.8, 0.8)
        self._temp  = float(np.clip(self._temp, 10, 42))
        self._umid += np.random.uniform(-1.5, 1.5)
        self._umid  = float(np.clip(self._umid, 15, 95))
        return round(self._temp, 1), round(self._umid, 1)

    def _ler_bmp280(self):
        """Simula barômetro."""
        pressao = self._pressao + np.random.uniform(-0.5, 0.5)
        return round(pressao, 2)

    def _ler_uv(self):
        """Simula sensor UV — maior ao meio-dia."""
        hora = datetime.now().hour
        pico = max(0, 1 - abs(hora - 12) / 6)
        uv   = pico * np.random.uniform(6, 12)
        return round(max(0, uv), 2)

    def _ler_ldr(self):
        """Simula LDR de luminosidade (0–1023 ADC)."""
        return int(np.random.uniform(200, 1023))

    def _ler_anemometro(self):
        """Simula velocidade do vento km/h."""
        self._vento += np.random.uniform(-2, 2)
        self._vento  = float(np.clip(self._vento, 0, 70))
        return round(self._vento, 1)

    def _ler_pluviometro(self):
        """Simula chuva acumulada (mm) — evento estocástico."""
        chuva = float(np.random.choice([0, 0, 0, 0, np.random.uniform(0.2, 8)]))
        self._chuva_acc += chuva
        return round(chuva, 2)

    def _verificar_alertas(self, leitura: dict) -> list:
        alertas = []
        if leitura["TEMP_C"] > 38:
            alertas.append(("ONDA_CALOR",
                            f"Temperatura crítica: {leitura['TEMP_C']}°C. Risco de estresse térmico nas culturas.",
                            "ALTA"))
        if leitura["UMID_AR_PCT"] < 25:
            alertas.append(("SECA_AR",
                            f"Umidade do ar crítica: {leitura['UMID_AR_PCT']}%. Risco de ressecamento foliar.",
                            "ALTA"))
        if leitura["VENTO_KMH"] > 50:
            alertas.append(("VENTO_FORTE",
                            f"Vento forte: {leitura['VENTO_KMH']} km/h. Risco de acamamento de plantas.",
                            "MÉDIA"))
        if leitura["CHUVA_MM"] > 30:
            alertas.append(("CHUVA_INTENSA",
                            f"Chuva intensa: {leitura['CHUVA_MM']} mm/ciclo. Monitorar drenagem.",
                            "MÉDIA"))
        if leitura["INDICE_UV"] > 10:
            alertas.append(("UV_EXTREMO",
                            f"Índice UV extremo: {leitura['INDICE_UV']}. Proteger operadores rurais.",
                            "ALTA"))
        return alertas

    def leitura_completa(self) -> dict:
        """Retorna uma leitura completa de todos os sensores."""
        self._ciclo += 1
        temp, umid = self._ler_dht22()
        pressao    = self._ler_bmp280()
        uv         = self._ler_uv()
        ldr        = self._ler_ldr()
        vento      = self._ler_anemometro()
        chuva      = self._ler_pluviometro()

        leitura = {
            "CICLO":        self._ciclo,
            "TIMESTAMP":    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "TEMP_C":       temp,
            "UMID_AR_PCT":  umid,
            "PRESSAO_HPA":  pressao,
            "INDICE_UV":    uv,
            "LUMINOSI":     ldr,
            "VENTO_KMH":    vento,
            "CHUVA_MM":     chuva,
            "CHUVA_ACC_MM": round(self._chuva_acc, 2),
            "LAT":          self.lat,
            "LON":          self.lon,
        }
        alertas = self._verificar_alertas(leitura)
        leitura["ALERTAS"] = alertas
        leitura["STATUS_ALERTA"] = "ALERTA" if alertas else "NORMAL"
        return leitura

    def salvar_leitura_banco(self, leitura: dict):
        conn = sqlite3.connect(DB_PATH)
        conn.execute(
            """INSERT INTO LEITURAS_ESTACAO
               (TIMESTAMP,TEMP_C,UMID_AR_PCT,PRESSAO_HPA,INDICE_UV,LUMINOSI,VENTO_KMH,CHUVA_MM,STATUS_ALERTA)
               VALUES (?,?,?,?,?,?,?,?,?)""",
            (leitura["TIMESTAMP"], leitura["TEMP_C"], leitura["UMID_AR_PCT"],
             leitura["PRESSAO_HPA"], leitura["INDICE_UV"], leitura["LUMINOSI"],
             leitura["VENTO_KMH"], leitura["CHUVA_MM"], leitura["STATUS_ALERTA"]),
        )
        for tipo, msg, sev in leitura["ALERTAS"]:
            conn.execute(
                "INSERT INTO ALERTAS_ESTACAO(TIMESTAMP,TIPO,MENSAGEM,SEVERIDADE) VALUES (?,?,?,?)",
                (leitura["TIMESTAMP"], tipo, msg, sev),
            )
        conn.commit()
        conn.close()


def buscar_ultimas_leituras(n: int = 50):
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT * FROM LEITURAS_ESTACAO ORDER BY ID DESC LIMIT ?", (n,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def buscar_alertas(n: int = 20):
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT * FROM ALERTAS_ESTACAO ORDER BY ID DESC LIMIT ?", (n,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


# ─────────────────────────────────────────────────────────
# MAIN (standalone)
# ─────────────────────────────────────────────────────────

def rodar_estacao(n_ciclos: int = 12, intervalo: float = 0.4, verbose: bool = True):
    inicializar_banco()
    estacao = EstacaoSoloESP32(lat=-15.789, lon=-47.929, altitude_m=1172)
    leituras = []

    if verbose:
        print(f"\n{'═'*62}")
        print("  🛰️  ORBITAL AGRI INTEL — Estação de Solo ESP32")
        print(f"  Lat={estacao.lat}  Lon={estacao.lon}  Alt={estacao.altitude}m")
        print(f"{'═'*62}")

    for _ in range(n_ciclos):
        L = estacao.leitura_completa()
        estacao.salvar_leitura_banco(L)
        leituras.append(L)

        if verbose:
            alerta_icon = "🚨" if L["STATUS_ALERTA"] == "ALERTA" else "🟢"
            print(
                f"  [{L['CICLO']:02d}] {L['TIMESTAMP']}  "
                f"T={L['TEMP_C']:4.1f}°C  "
                f"U={L['UMID_AR_PCT']:4.1f}%  "
                f"UV={L['INDICE_UV']:4.2f}  "
                f"Chuva={L['CHUVA_MM']:4.1f}mm  "
                f"Vento={L['VENTO_KMH']:4.1f}km/h  "
                f"{alerta_icon}"
            )
            for tipo, msg, sev in L["ALERTAS"]:
                print(f"       ⚠️  [{sev}] {tipo}: {msg}")

        time.sleep(intervalo)

    if verbose:
        print(f"\n✅ {n_ciclos} leituras gravadas em {DB_PATH}")

    return leituras


if __name__ == "__main__":
    print("\n🚀 Iniciando Estação de Solo IoT...")
    rodar_estacao(n_ciclos=10, intervalo=0.3)
    print("\n✅ Módulo IoT concluído!")
