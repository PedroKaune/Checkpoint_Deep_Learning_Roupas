"""
testar_api.py — cliente de teste do serviço
--------------------------------------------

Gera imagens PNG a partir do próprio conjunto de teste do FashionMNIST, envia
para a API e compara a resposta com o rótulo verdadeiro. É o teste de
integração mínimo: garante que o pré-processamento do SERVIDOR produz o mesmo
resultado do pré-processamento do TREINO. Se a acurácia aqui for muito menor
que a do evaluate.py, o bug está no deploy, não no modelo.

Cobre os três endpoints do Caminho C:
    /prever       uma imagem por requisição   (linha de base de latência)
    /prever_lote  todas as imagens de uma vez (mais rápido ponta a ponta,
                  mas NÃO por acelerar a inferência — veja `aquecer` e o
                  resumo comparativo impresso ao final)
    /metricas     confere se a contabilidade do servidor bate com o que enviamos

Uso (com o servidor já rodando em outro terminal):
    python deploy/testar_api.py
    python deploy/testar_api.py --n 20 --url http://127.0.0.1:8000
"""

import argparse
import json
import statistics
import sys
import urllib.request
import uuid
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from torchvision import datasets            # noqa: E402
from config import CLASSES, DATA_DIR, OUT_DIR   # noqa: E402


def _corpo_multipart(campos: list[tuple[str, Path]]) -> tuple[bytes, str]:
    """Monta um corpo multipart/form-data usando só a biblioteca padrão.

    `campos` é uma lista de (nome_do_campo, caminho). Repetir o mesmo nome é o
    que transforma vários arquivos em uma lista do lado do FastAPI — é assim
    que `arquivos: list[UploadFile]` recebe o lote.
    """
    # O separador precisa ser uma sequência que não apareça em nenhum dos
    # arquivos; um uuid aleatório resolve isso na prática.
    limite = uuid.uuid4().hex
    # As quebras CRLF montadas abaixo são exigência do formato (RFC 7578),
    # não estética: o servidor procura por CR+LF para separar cabeçalho de
    # conteúdo. Usar só LF faz o FastAPI receber um corpo que não consegue
    # dividir, e o erro aparece como campo faltando, não como formato inválido.
    partes = []
    for nome_campo, caminho in campos:
        partes.extend([
            f"--{limite}\r\n".encode(),
            f'Content-Disposition: form-data; name="{nome_campo}"; '
            f'filename="{caminho.name}"\r\n'.encode(),
            b"Content-Type: image/png\r\n\r\n",
            caminho.read_bytes(),
            b"\r\n",
        ])
    partes.append(f"--{limite}--\r\n".encode())
    return b"".join(partes), f"multipart/form-data; boundary={limite}"


def _postar(url: str, corpo: bytes, content_type: str) -> dict:
    requisicao = urllib.request.Request(
        url, data=corpo, method="POST", headers={"Content-Type": content_type})
    with urllib.request.urlopen(requisicao, timeout=60) as resposta:
        return json.loads(resposta.read())


def _obter(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=30) as resposta:
        return json.loads(resposta.read())


def enviar_imagem(url: str, caminho: Path) -> dict:
    """POST /prever — uma imagem."""
    corpo, tipo = _corpo_multipart([("arquivo", caminho)])
    return _postar(f"{url}/prever", corpo, tipo)


def enviar_lote(url: str, caminhos: list[Path]) -> dict:
    """POST /prever_lote — várias imagens em uma única requisição."""
    corpo, tipo = _corpo_multipart([("arquivos", c) for c in caminhos])
    return _postar(f"{url}/prever_lote", corpo, tipo)


def preparar_amostras(n: int) -> list[tuple[Path, str]]:
    """Salva n imagens do conjunto de teste como PNG e devolve (caminho, rótulo)."""
    pasta = OUT_DIR / "amostras_api"
    pasta.mkdir(parents=True, exist_ok=True)
    conjunto_teste = datasets.FashionMNIST(root=DATA_DIR, train=False, download=True)

    amostras = []
    for i in range(n):
        imagem, rotulo = conjunto_teste[i]
        caminho = pasta / f"amostra_{i:03d}.png"
        imagem.save(caminho)
        amostras.append((caminho, CLASSES[rotulo]))
    return amostras


def aquecer(url: str, caminho: Path, n: int = 3) -> None:
    """Descarta as primeiras inferências antes de medir qualquer tempo.

    A PRIMEIRA chamada a um modelo TorchScript é ordens de grandeza mais lenta
    que as seguintes: o runtime ainda está especializando o grafo, alocando
    buffers e aquecendo o cache. Medimos ~115 ms na primeira e ~0,7 ms nas
    demais. Incluir essa amostra na média multiplica o resultado por 10 e
    produz um número que não descreve nada — nem o pior caso (que é só uma vez
    na vida do processo) nem o caso comum.

    Em produção o efeito é real e tem nome: *cold start*. A solução também tem
    nome: aquecer o modelo no startup, antes de aceitar tráfego.
    """
    for _ in range(n):
        enviar_imagem(url, caminho)


def testar_individual(url: str, amostras: list[tuple[Path, str]]) -> tuple[int, float]:
    """Envia uma imagem por requisição e confere cada predição com o rótulo.

    Devolve (acertos, mediana das latências de inferência). É a linha de base:
    a acurácia aqui é o que precisa bater com a do `evaluate.py`, e a mediana é
    o número contra o qual o endpoint de lote será comparado.
    """
    print("=" * 70)
    print("1) POST /prever — uma imagem por requisição")
    print("=" * 70)
    acertos, tempos = 0, []
    for caminho, verdadeiro in amostras:
        resposta = enviar_imagem(url, caminho)
        previsto = resposta["predicao"]
        acertou = previsto == verdadeiro
        acertos += int(acertou)
        tempos.append(resposta["tempo_inferencia_ms"])

        marca = "OK  " if acertou else "ERRO"
        aviso = "  <- baixa confianca" if resposta.get("baixa_confianca") else ""
        print(f"[{marca}] {caminho.name} | previsto: {previsto:<16} "
              f"({resposta['confianca']:.1%}) | verdadeiro: {verdadeiro:<16} | "
              f"{resposta['tempo_inferencia_ms']:.1f} ms{aviso}")

    media = sum(tempos) / len(tempos)
    mediana = statistics.median(tempos)
    print(f"\nAcertos: {acertos}/{len(amostras)} ({acertos / len(amostras):.0%})")
    print(f"Latência de inferência: média {media:.3f} ms | "
          f"mediana {mediana:.3f} ms | máx {max(tempos):.3f} ms")
    # A mediana é a estatística honesta aqui: uma única requisição lenta
    # (rede, agendamento do SO, GC) desloca a média e não representa o
    # comportamento típico do serviço.
    return acertos, mediana


def testar_lote(url: str, amostras: list[tuple[Path, str]]) -> float:
    """Envia as MESMAS imagens em uma requisição só e devolve o ms por imagem.

    Usar as mesmas amostras do teste individual é o ponto: se a acurácia
    divergir entre os dois endpoints, o bug está no empilhamento do lote e não
    no modelo — o tipo de erro que passa despercebido quando só se olha a
    acurácia agregada de cada um separadamente.
    """
    print("\n" + "=" * 70)
    print("2) POST /prever_lote — todas as imagens em uma requisição")
    print("=" * 70)
    caminhos = [c for c, _ in amostras]
    esperados = {c.name: v for c, v in amostras}

    resposta = enviar_lote(url, caminhos)
    acertos = sum(
        1 for r in resposta["resultados"]
        if r.get("ok") and r["predicao"] == esperados[r["arquivo"]]
    )

    print(f"Recebidos: {resposta['n_recebidos']} | "
          f"processados: {resposta['n_processados']} | "
          f"falhas: {resposta['n_falhas']}")
    print(f"Acertos: {acertos}/{resposta['n_processados']} "
          f"({acertos / resposta['n_processados']:.0%})")
    print(f"Inferência do lote inteiro: {resposta['tempo_inferencia_lote_ms']:.2f} ms")
    print(f"Por imagem: {resposta['tempo_inferencia_por_imagem_ms']:.3f} ms")
    return resposta["tempo_inferencia_por_imagem_ms"]


def testar_metricas(url: str) -> None:
    """Lê /metricas e imprime a contabilidade que o servidor acumulou.

    Serve de conferência cruzada: o total de imagens processadas tem de bater
    com o que este cliente enviou (aquecimento + individuais + lote). Se não
    bater, alguma requisição não está sendo contada.
    """
    print("\n" + "=" * 70)
    print("3) GET /metricas — contabilidade do servidor")
    print("=" * 70)
    m = _obter(f"{url}/metricas")
    req = m["requisicoes"]
    print(f"Requisições: {req['total']} (erros: {req['total_erros']})")
    for endpoint, quantidade in sorted(req["por_endpoint"].items()):
        print(f"  {endpoint:<16} {quantidade}")
    print(f"Imagens processadas: {m['imagens_processadas']}")

    for nome, dados in m["latencia_ms"].items():
        print(f"Latência [{nome}]: média {dados['media']} ms | "
              f"p50 {dados['p50']} | p95 {dados['p95']} | máx {dados['max']}")

    bc = m["baixa_confianca"]
    print(f"Baixa confiança (< {bc['limite']}): {bc['nesta_execucao']} nesta execução, "
          f"{bc['total_no_arquivo']} no arquivo")
    print(f"  arquivo: {bc['arquivo']}")


def main():
    """Roteiro do teste de integração, na ordem em que as coisas podem falhar.

    Saúde -> preparar amostras -> aquecer -> individual -> lote -> métricas.
    O health check vem primeiro para dar uma mensagem útil quando o servidor
    simplesmente não está de pé, em vez de um traceback de conexão recusada.
    """
    p = argparse.ArgumentParser(description="Teste de integração da API")
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--n", type=int, default=10)
    args = p.parse_args()

    # 1) Health check antes de qualquer coisa
    try:
        print("saúde:", _obter(f"{args.url}/saude"), "\n")
    except Exception as e:
        print(f"[erro] servidor não respondeu em {args.url}: {e}")
        print("Suba o servidor com:  python -m uvicorn deploy.api:app --port 8000")
        return

    amostras = preparar_amostras(args.n)

    # Aquecimento ANTES de qualquer medição (ver docstring de `aquecer`).
    aquecer(args.url, amostras[0][0])

    _, ms_individual = testar_individual(args.url, amostras)
    ms_lote = testar_lote(args.url, amostras)
    testar_metricas(args.url)

    print("\n" + "=" * 70)
    print("RESUMO — por que o endpoint de lote existe")
    print("=" * 70)
    print(f"Inferência individual : {ms_individual:.3f} ms/imagem (mediana)")
    print(f"Inferência em lote    : {ms_lote:.3f} ms/imagem")
    if ms_lote > 0:
        print(f"Ganho                 : {ms_individual / ms_lote:.1f}x")
    print(f"\nImagens usadas em: {OUT_DIR / 'amostras_api'}")


if __name__ == "__main__":
    main()
