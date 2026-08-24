"""
metricas.py — ETAPA 7 (parte D): observabilidade do serviço
------------------------------------------------------------

Um serviço em produção que você não consegue medir é um serviço que você não
consegue operar. Este módulo mantém o registro em memória de tudo que a API
processou: quantas requisições, quantas falharam e quanto tempo cada uma levou.

Duas decisões que valem explicar na apresentação:

1. Medimos DOIS tempos diferentes. `inferencia` é só o forward do modelo;
   `total` é o handler inteiro (ler o upload, decodificar o PNG, redimensionar,
   normalizar e só então inferir). A distância entre os dois diz onde o tempo
   realmente vai — e a resposta não é a que a intuição sugere.

   Medido neste serviço (mediana de 300 repetições, imagem 28x28):
       pré-processamento (PIL + normalizar) : 0,319 ms
       inferência (forward do modelo)       : 0,638 ms  <- 2x mais caro

   Ou seja: aqui a rede domina o pré-processamento. Mas os dois juntos somam
   menos de 1 ms, enquanto uma requisição HTTP completa custa ~6 ms no host e
   ~22 ms através do contêiner. O gargalo real não está em nenhum dos dois —
   está no transporte. É exatamente para descobrir esse tipo de coisa que se
   instrumenta antes de otimizar.

2. O acesso é protegido por um Lock. O uvicorn atende requisições
   concorrentemente, e `contador += 1` não é atômico em Python — duas
   requisições simultâneas podem ler o mesmo valor e escrever o mesmo
   resultado, perdendo uma contagem. É um bug que não aparece em teste manual e
   aparece em produção.

Limitação honesta: este registro vive na memória do processo. Ao reiniciar o
contêiner, zera; e com várias réplicas cada uma teria seus próprios números. Em
produção de verdade isso vira um exportador Prometheus ou equivalente.
"""

import threading
import time
from collections import Counter, deque

# Quantas amostras de latência guardamos para calcular percentis. Limitado de
# propósito: uma lista que cresce para sempre é um vazamento de memória.
MAX_AMOSTRAS = 1000


def _percentil(valores: list[float], fracao: float) -> float:
    """Percentil pelo método do vizinho mais próximo (suficiente aqui)."""
    if not valores:
        return 0.0
    ordenados = sorted(valores)
    indice = min(int(round(fracao * (len(ordenados) - 1))), len(ordenados) - 1)
    return ordenados[indice]


class RegistroMetricas:
    """Acumulador thread-safe de contagens e latências do serviço."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        # time.time() e não perf_counter(): uptime é para leitura humana e
        # precisa sobreviver como data/hora, não como contador monotônico.
        self._inicio = time.time()
        self._por_endpoint: Counter[str] = Counter()
        self._erros: Counter[str] = Counter()
        self._imagens = 0
        self._baixa_confianca = 0
        self._lat_total: deque[float] = deque(maxlen=MAX_AMOSTRAS)
        self._lat_inferencia: deque[float] = deque(maxlen=MAX_AMOSTRAS)

    # --- escrita ---------------------------------------------------------
    def registrar_requisicao(self, endpoint: str, ms_total: float,
                             ms_inferencia: float, n_imagens: int = 1) -> None:
        """Contabiliza uma requisição servida com sucesso.

        `n_imagens` existe porque uma requisição de lote conta como UMA
        requisição e N imagens: são perguntas diferentes ("quanto tráfego
        chega?" e "quanto trabalho é feito?") e misturá-las esconde as duas.
        """
        with self._lock:
            self._por_endpoint[endpoint] += 1
            self._imagens += n_imagens
            self._lat_total.append(ms_total)
            self._lat_inferencia.append(ms_inferencia)

    def registrar_erro(self, endpoint: str) -> None:
        """Conta uma requisição que falhou, sem contá-la como requisição servida.

        Os dois contadores são separados de propósito: somar erro em
        `_por_endpoint` inflaria o total e as latências ficariam calculadas
        sobre um denominador que inclui requisições que nunca chegaram a rodar.
        """
        with self._lock:
            self._erros[endpoint] += 1

    def registrar_baixa_confianca(self, quantidade: int = 1) -> None:
        """Soma predições duvidosas desta execução do processo.

        Aceita `quantidade` porque um lote pode produzir várias de uma vez.
        Este número é o do processo atual; o acumulado histórico vem do arquivo,
        via `registro.contar_registros()`.
        """
        with self._lock:
            self._baixa_confianca += quantidade

    # --- leitura ---------------------------------------------------------
    def resumo(self) -> dict:
        """Devolve uma fotografia dos números. Cópias, nunca as estruturas
        internas — quem chama não deve conseguir alterar o registro."""
        # Dentro do lock, só cópia: `list(deque)` e `dict(Counter)` são O(n)
        # baratos. As estatísticas (ordenar para percentil, somar, arredondar)
        # ficam DEPOIS do bloco, sobre as cópias locais — segurar o lock durante
        # cálculo bloquearia toda requisição que quisesse registrar algo.
        with self._lock:
            total_req = sum(self._por_endpoint.values())
            lat_total = list(self._lat_total)
            lat_inf = list(self._lat_inferencia)
            resumo = {
                "uptime_segundos": round(time.time() - self._inicio, 1),
                "requisicoes": {
                    "total": total_req,
                    "por_endpoint": dict(self._por_endpoint),
                    "erros": dict(self._erros),
                    "total_erros": sum(self._erros.values()),
                },
                "imagens_processadas": self._imagens,
                "predicoes_baixa_confianca": self._baixa_confianca,
            }

        def estatisticas(amostras: list[float]) -> dict:
            if not amostras:
                return {"media": 0.0, "p50": 0.0, "p95": 0.0, "min": 0.0, "max": 0.0,
                        "amostras": 0}
            return {
                "media": round(sum(amostras) / len(amostras), 2),
                "p50": round(_percentil(amostras, 0.50), 2),
                "p95": round(_percentil(amostras, 0.95), 2),
                "min": round(min(amostras), 2),
                "max": round(max(amostras), 2),
                "amostras": len(amostras),
            }

        resumo["latencia_ms"] = {
            "requisicao_completa": estatisticas(lat_total),
            "somente_inferencia": estatisticas(lat_inf),
        }
        return resumo
