"""
registro.py — ETAPA 7 (parte D): registro de predições de baixa confiança
---------------------------------------------------------------------------

O README fecha com uma pergunta que todo tutorial ignora: "e depois do deploy?".
Uma das respostas está aqui. Quando o modelo devolve uma confiança baixa, isso
quase sempre significa que a imagem está FORA do domínio em que ele foi
treinado — iluminação diferente, peça de roupa que não existe nas 10 classes,
foto com fundo claro. São exatamente as amostras que valem a pena rotular à mão
e usar no próximo retreino.

Formato escolhido: JSON Lines (um objeto JSON por linha).
  * Append é atômico o bastante e barato — não precisa reescrever o arquivo.
  * Cada linha é independente: o arquivo continua legível mesmo se o processo
    morrer no meio de uma escrita.
  * Um `pandas.read_json(..., lines=True)` lê o histórico inteiro para análise.

Decisão de engenharia importante: falha ao registrar NÃO derruba a predição.
O cliente pediu uma classificação, e a classificação funcionou — perder o log
por um disco cheio é ruim, mas devolver erro 500 para o usuário é pior. O erro
não é engolido em silêncio: vai para o log do servidor e conta nas métricas.
"""

import json
import logging
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger("api.registro")

# Abaixo desta confiança, a predição é considerada duvidosa e vai para o
# arquivo. Configurável por variável de ambiente para poder ajustar em produção
# sem reconstruir a imagem Docker.
LIMITE_CONFIANCA = float(os.getenv("LIMITE_CONFIANCA", "0.5"))

RAIZ = Path(__file__).resolve().parents[1]
CAMINHO_LOG = Path(os.getenv(
    "CAMINHO_LOG_BAIXA_CONFIANCA",
    str(RAIZ / "outputs" / "predicoes_baixa_confianca.jsonl"),
))

_lock = threading.Lock()


def e_baixa_confianca(confianca: float) -> bool:
    """Decide se a predição vai para o arquivo de revisão.

    Comparação estrita: uma confiança de exatamente 0,5 NÃO é registrada. A
    escolha é arbitrária, mas precisa estar em um lugar só — se cada endpoint
    escrevesse `< 0.5` na mão, mudar o limite viraria caça ao literal.
    """
    return confianca < LIMITE_CONFIANCA


def registrar(arquivo: str, predicao: str, confianca: float,
              top3: list[dict], endpoint: str) -> bool:
    """Acrescenta uma linha ao arquivo de baixa confiança.

    Devolve True se conseguiu registrar. Nunca levanta exceção: o chamador está
    no meio de responder uma requisição bem-sucedida.
    """
    entrada = {
        "instante": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "endpoint": endpoint,
        "arquivo": arquivo,
        "predicao": predicao,
        "confianca": round(float(confianca), 4),
        "limite": LIMITE_CONFIANCA,
        "top3": top3,
    }
    try:
        with _lock:
            CAMINHO_LOG.parent.mkdir(parents=True, exist_ok=True)
            with CAMINHO_LOG.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entrada, ensure_ascii=False) + "\n")
        return True
    except OSError as e:
        # Visível no log do servidor, mas sem quebrar a resposta ao cliente.
        logger.warning("falha ao registrar baixa confiança em %s: %s", CAMINHO_LOG, e)
        return False


def contar_registros() -> int:
    """Quantas linhas o arquivo tem hoje. Usado pelo endpoint /metricas para
    mostrar o acumulado histórico, não só o desta execução do processo."""
    try:
        with CAMINHO_LOG.open("r", encoding="utf-8") as f:
            return sum(1 for linha in f if linha.strip())
    except FileNotFoundError:
        # Arquivo ainda não existe = nenhuma predição duvidosa até agora. É uma
        # resposta legítima, não uma falha.
        return 0
    except OSError as e:
        # -1 e não 0: aqui o arquivo existe e não pôde ser lido. "Não sei" é
        # informação diferente de "zero", e quem lê /metricas precisa distinguir.
        logger.warning("falha ao ler %s: %s", CAMINHO_LOG, e)
        return -1
