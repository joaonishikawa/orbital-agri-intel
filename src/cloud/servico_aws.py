"""
ORBITAL AGRI INTEL — Sub GS 2026.1
Módulo 4: Cloud AWS — Serviço de Alertas e Análise Preditiva

Integra os dados de satélite (ML), visão computacional e IoT
para disparar alertas inteligentes via AWS SNS.

Serviços AWS usados (simulados / configuráveis):
  - AWS SNS     → Mensageria (Email + SMS)
  - AWS Lambda  → Trigger automático ao receber nova leitura
  - AWS S3      → Armazenamento das imagens orbitais
  - AWS SageMaker → (referenciado) Deploy do modelo ML em produção
"""

import os
import json
from datetime import datetime
from typing import Optional

AWS_REGION    = os.environ.get("AWS_REGION",    "sa-east-1")  # São Paulo
SNS_TOPIC_ARN = os.environ.get("SNS_TOPIC_ARN", "")
MODO_SIMULADO = not bool(SNS_TOPIC_ARN)

try:
    import boto3
    BOTO3_OK = True
except ImportError:
    BOTO3_OK = False


# ─────────────────────────────────────────────────────────
# TEMPLATES DE ALERTA
# ─────────────────────────────────────────────────────────

TEMPLATES = {
    "NDVI_CRITICO": lambda d: (
        f"🛰️ ALERTA ORBITAL AGRI INTEL — NDVI CRÍTICO\n"
        f"Região: {d.get('regiao','N/A')}\n"
        f"NDVI detectado: {d.get('ndvi','N/A')} (mínimo ideal: 0.30)\n"
        f"Possível causa: seca severa, pragas ou queimada\n"
        f"Ação: Acionar equipe de campo para inspeção. Verificar imagens Sentinel-2 dos últimos 10 dias.\n"
        f"Data/Hora: {datetime.now().strftime('%d/%m/%Y %H:%M')}\n"
        f"— OrbitalAgriIntel Cloud"
    ),
    "RISCO_SECA_ALTO": lambda d: (
        f"⚠️ ALERTA ORBITAL AGRI INTEL — RISCO DE SECA ALTO\n"
        f"Região: {d.get('regiao','N/A')}  |  Cultura: {d.get('cultura','N/A')}\n"
        f"Precipitação acumulada: {d.get('precip','N/A')} mm (crítico < 40 mm)\n"
        f"Temperatura superficial: {d.get('lst','N/A')}°C\n"
        f"Produtividade estimada: {d.get('prod','N/A')} ton/ha\n"
        f"Ação: Acionar irrigação de emergência. Verificar reservatórios.\n"
        f"Data/Hora: {datetime.now().strftime('%d/%m/%Y %H:%M')}\n"
        f"— OrbitalAgriIntel Cloud"
    ),
    "QUEIMADA_DETECTADA": lambda d: (
        f"🔥 ALERTA ORBITAL AGRI INTEL — QUEIMADA DETECTADA\n"
        f"Coordenadas: Lat={d.get('lat','?')}  Lon={d.get('lon','?')}\n"
        f"Área afetada: {d.get('area_ha','?')} ha (estimado por visão computacional)\n"
        f"Confiança do modelo: {d.get('conf','?')}%\n"
        f"Ação URGENTE: Notificar IBAMA/INPE. Acionar brigada anti-incêndio.\n"
        f"Data/Hora: {datetime.now().strftime('%d/%m/%Y %H:%M')}\n"
        f"— OrbitalAgriIntel Cloud"
    ),
    "ESTACAO_SOLO": lambda d: (
        f"📡 ALERTA ORBITAL AGRI INTEL — ESTAÇÃO DE SOLO\n"
        f"Sensor: {d.get('tipo','N/A')}\n"
        f"Leitura: {d.get('valor','N/A')}\n"
        f"Mensagem: {d.get('mensagem','N/A')}\n"
        f"Severidade: {d.get('severidade','MÉDIA')}\n"
        f"Data/Hora: {datetime.now().strftime('%d/%m/%Y %H:%M')}\n"
        f"— OrbitalAgriIntel Cloud"
    ),
}


def _get_sns():
    if not BOTO3_OK:
        raise RuntimeError("boto3 não instalado. Execute: pip install boto3")
    return boto3.client(
        "sns",
        region_name=AWS_REGION,
        aws_access_key_id=os.environ.get("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=os.environ.get("AWS_SECRET_ACCESS_KEY"),
    )


def enviar_alerta(tipo: str, dados: dict, assunto: str = None) -> dict:
    """
    Publica alerta no tópico SNS ou simula se não configurado.
    """
    template = TEMPLATES.get(tipo)
    mensagem = template(dados) if template else f"Alerta {tipo}: {json.dumps(dados, ensure_ascii=False)}"
    assunto  = assunto or f"🛰️ OrbitalAgriIntel — {tipo}"

    payload = {
        "tipo":      tipo,
        "assunto":   assunto,
        "mensagem":  mensagem,
        "timestamp": datetime.now().isoformat(),
        "arn":       SNS_TOPIC_ARN,
    }

    if MODO_SIMULADO or not SNS_TOPIC_ARN:
        print(f"\n{'─'*60}")
        print(f"📧 [MODO SIMULADO — AWS SNS] {assunto}")
        print(mensagem)
        print(f"{'─'*60}")
        payload["status"] = "SIMULADO"
        return payload

    try:
        client = _get_sns()
        resp = client.publish(
            TopicArn=SNS_TOPIC_ARN,
            Subject=assunto[:100],
            Message=mensagem,
        )
        payload["status"]     = "ENVIADO"
        payload["message_id"] = resp.get("MessageId", "")
        print(f"✅ SNS enviado! MessageId={payload['message_id']}")
    except Exception as e:
        payload["status"] = f"ERRO: {e}"
        print(f"❌ Falha SNS: {e}")

    return payload


# ─────────────────────────────────────────────────────────
# LAMBDA HANDLER (simulado localmente)
# ─────────────────────────────────────────────────────────

def lambda_handler(event: dict, context=None) -> dict:
    """
    Handler AWS Lambda.
    Em produção: deployar com `sam deploy` ou `serverless deploy`.
    Localmente: chamado pelo dashboard ao receber nova leitura.

    Trigger: nova leitura IoT → DynamoDB Stream → Lambda → SNS
    """
    source = event.get("source", "UNKNOWN")
    dados  = event.get("dados", {})
    tipo   = event.get("tipo_alerta", "ESTACAO_SOLO")

    print(f"\n🔁 Lambda invocado — source={source}  tipo={tipo}")
    resultado = enviar_alerta(tipo, dados)

    return {
        "statusCode": 200,
        "body": json.dumps(resultado, ensure_ascii=False),
    }


# ─────────────────────────────────────────────────────────
# HELPERS POR TIPO DE EVENTO
# ─────────────────────────────────────────────────────────

def alerta_ndvi_critico(ndvi: float, regiao: str):
    return enviar_alerta("NDVI_CRITICO", {"ndvi": ndvi, "regiao": regiao})


def alerta_risco_seca(regiao: str, cultura: str, precip: float, lst: float, prod: float):
    return enviar_alerta("RISCO_SECA_ALTO",
                         {"regiao": regiao, "cultura": cultura,
                          "precip": precip, "lst": lst, "prod": prod})


def alerta_queimada(lat: float, lon: float, area_ha: float, conf: float):
    return enviar_alerta("QUEIMADA_DETECTADA",
                         {"lat": lat, "lon": lon,
                          "area_ha": area_ha, "conf": round(conf * 100, 1)})


def alerta_iot(tipo: str, valor, mensagem: str, severidade: str = "MÉDIA"):
    return enviar_alerta("ESTACAO_SOLO",
                         {"tipo": tipo, "valor": valor,
                          "mensagem": mensagem, "severidade": severidade})


# ─────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n🚀 Iniciando Módulo Cloud AWS...")
    print(f"   Modo: {'SIMULADO (configure SNS_TOPIC_ARN para usar AWS real)' if MODO_SIMULADO else 'AWS REAL'}")
    print(f"   Região: {AWS_REGION}")

    alerta_ndvi_critico(ndvi=0.18, regiao="Semiárido-BA")
    alerta_risco_seca("Cerrado-MT", "Soja", precip=22.0, lst=38.5, prod=1.8)
    alerta_queimada(lat=-12.5, lon=-49.3, area_ha=450.0, conf=0.93)

    # Simula Lambda
    evento_lambda = {
        "source": "IoT_Ground_Station",
        "tipo_alerta": "ESTACAO_SOLO",
        "dados": {
            "tipo": "ONDA_CALOR",
            "valor": "41.2°C",
            "mensagem": "Temperatura crítica. Risco de estresse térmico.",
            "severidade": "ALTA",
        }
    }
    resposta = lambda_handler(evento_lambda)
    print(f"\n✅ Lambda retornou: {resposta['statusCode']}")
    print("✅ Módulo Cloud AWS concluído!")
