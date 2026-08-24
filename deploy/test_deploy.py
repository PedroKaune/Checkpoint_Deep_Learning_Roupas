"""
test_deploy.py — testes dos módulos de observabilidade do serviço
------------------------------------------------------------------

Testamos aqui a lógica pura das extensões do Caminho C — contagem de
requisições, cálculo de latência e registro de baixa confiança — sem subir o
servidor e sem carregar o modelo. São testes rápidos (milissegundos), que rodam
mesmo em uma máquina sem os artefatos de treino.

O teste de ponta a ponta, com o servidor de pé e o modelo real respondendo, é o
`testar_api.py`. Os dois se complementam: este pega erro de lógica, aquele pega
erro de integração (o pré-processamento divergente, que é o bug silencioso mais
comum em deploy de visão computacional).

Rodar:
    python -m pytest deploy/test_deploy.py -v
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from metricas import RegistroMetricas, _percentil   # noqa: E402
import registro                                     # noqa: E402


# --------------------------------------------------------------------------
# RegistroMetricas
# --------------------------------------------------------------------------

def test_registro_novo_comeca_zerado():
    # Arrange / Act
    resumo = RegistroMetricas().resumo()

    # Assert
    assert resumo["requisicoes"]["total"] == 0
    assert resumo["imagens_processadas"] == 0
    assert resumo["latencia_ms"]["requisicao_completa"]["media"] == 0.0


def test_conta_requisicoes_por_endpoint():
    m = RegistroMetricas()

    m.registrar_requisicao("/prever", ms_total=10.0, ms_inferencia=2.0)
    m.registrar_requisicao("/prever", ms_total=12.0, ms_inferencia=3.0)
    m.registrar_requisicao("/prever_lote", ms_total=40.0, ms_inferencia=8.0,
                           n_imagens=16)

    resumo = m.resumo()
    assert resumo["requisicoes"]["total"] == 3
    assert resumo["requisicoes"]["por_endpoint"] == {"/prever": 2, "/prever_lote": 1}
    assert resumo["imagens_processadas"] == 18   # 1 + 1 + 16


def test_calcula_media_das_latencias():
    m = RegistroMetricas()
    for ms in (10.0, 20.0, 30.0):
        m.registrar_requisicao("/prever", ms_total=ms, ms_inferencia=ms / 2)

    latencia = m.resumo()["latencia_ms"]
    assert latencia["requisicao_completa"]["media"] == 20.0
    assert latencia["somente_inferencia"]["media"] == 10.0
    assert latencia["requisicao_completa"]["max"] == 30.0
    assert latencia["requisicao_completa"]["amostras"] == 3


def test_erros_sao_contados_separadamente_das_requisicoes():
    """Uma requisição que falhou na validação não processou imagem nenhuma —
    contá-la junto com as bem-sucedidas distorceria a latência média."""
    m = RegistroMetricas()
    m.registrar_requisicao("/prever", ms_total=10.0, ms_inferencia=2.0)
    m.registrar_erro("/prever")
    m.registrar_erro("/prever")

    resumo = m.resumo()
    assert resumo["requisicoes"]["total"] == 1
    assert resumo["requisicoes"]["total_erros"] == 2
    assert resumo["requisicoes"]["erros"] == {"/prever": 2}


def test_resumo_nao_expoe_estruturas_internas():
    """Quem lê as métricas não pode conseguir alterá-las."""
    m = RegistroMetricas()
    m.registrar_requisicao("/prever", ms_total=10.0, ms_inferencia=2.0)

    resumo = m.resumo()
    resumo["requisicoes"]["por_endpoint"]["/prever"] = 999

    assert m.resumo()["requisicoes"]["por_endpoint"]["/prever"] == 1


def test_amostras_de_latencia_sao_limitadas():
    """Guardar toda latência para sempre é um vazamento de memória."""
    from metricas import MAX_AMOSTRAS

    m = RegistroMetricas()
    for i in range(MAX_AMOSTRAS + 50):
        m.registrar_requisicao("/prever", ms_total=float(i), ms_inferencia=1.0)

    assert m.resumo()["latencia_ms"]["requisicao_completa"]["amostras"] == MAX_AMOSTRAS


def test_percentil_de_lista_vazia_nao_quebra():
    assert _percentil([], 0.95) == 0.0


def test_percentil_ordena_antes_de_calcular():
    valores = [50.0, 10.0, 30.0, 20.0, 40.0]
    assert _percentil(valores, 0.0) == 10.0
    assert _percentil(valores, 1.0) == 50.0


def test_contagem_concorrente_nao_perde_registros():
    """`contador += 1` não é atômico em Python. Sem o Lock, duas threads podem
    ler o mesmo valor e escrever o mesmo resultado, perdendo uma contagem."""
    import threading

    m = RegistroMetricas()
    # 8 x 200 = 1.600 incrementos disputando o mesmo contador. Os números
    # são altos de propósito: com poucas iterações as threads terminam antes
    # de se sobreporem e o teste passaria mesmo SEM o Lock — o pior tipo de
    # teste, o que dá verde por não exercitar a condição que deveria testar.
    n_threads, por_thread = 8, 200

    def trabalhar():
        for _ in range(por_thread):
            m.registrar_requisicao("/prever", ms_total=1.0, ms_inferencia=0.5)

    threads = [threading.Thread(target=trabalhar) for _ in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert m.resumo()["requisicoes"]["total"] == n_threads * por_thread


# --------------------------------------------------------------------------
# registro (baixa confiança)
# --------------------------------------------------------------------------

@pytest.fixture
def log_temporario(tmp_path, monkeypatch):
    """Redireciona o arquivo de log para uma pasta temporária do pytest."""
    caminho = tmp_path / "predicoes_baixa_confianca.jsonl"
    monkeypatch.setattr(registro, "CAMINHO_LOG", caminho)
    return caminho


def test_limite_de_confianca_e_meio():
    assert registro.e_baixa_confianca(0.49) is True
    assert registro.e_baixa_confianca(0.51) is False


def test_limite_e_exclusivo_no_valor_exato():
    """0,5 exato NÃO é baixa confiança: o enunciado pede "abaixo de 0,5"."""
    assert registro.e_baixa_confianca(0.5) is False


def test_registra_uma_linha_json_por_predicao(log_temporario):
    top3 = [{"classe": "Camisa", "probabilidade": 0.42}]

    assert registro.registrar("a.png", "Camisa", 0.42, top3, "/prever") is True
    assert registro.registrar("b.png", "Casaco", 0.31, top3, "/prever_lote") is True

    linhas = log_temporario.read_text(encoding="utf-8").strip().split("\n")
    assert len(linhas) == 2

    primeira = json.loads(linhas[0])
    assert primeira["arquivo"] == "a.png"
    assert primeira["predicao"] == "Camisa"
    assert primeira["confianca"] == 0.42
    assert primeira["endpoint"] == "/prever"
    assert "instante" in primeira


def test_registra_criando_a_pasta_se_ela_nao_existir(tmp_path, monkeypatch):
    caminho = tmp_path / "nao" / "existe" / "log.jsonl"
    monkeypatch.setattr(registro, "CAMINHO_LOG", caminho)

    assert registro.registrar("a.png", "Bolsa", 0.2, [], "/prever") is True
    assert caminho.exists()


def test_falha_de_escrita_nao_levanta_excecao(tmp_path, monkeypatch):
    """O cliente pediu uma classificação e ela funcionou. Perder o log é ruim;
    devolver erro 500 por causa dele é pior."""
    def explodir(*args, **kwargs):
        raise OSError("disco cheio")

    monkeypatch.setattr(registro, "CAMINHO_LOG", tmp_path / "log.jsonl")
    monkeypatch.setattr(Path, "open", explodir)

    assert registro.registrar("a.png", "Tênis", 0.1, [], "/prever") is False


def test_contar_registros_sem_arquivo_devolve_zero(tmp_path, monkeypatch):
    monkeypatch.setattr(registro, "CAMINHO_LOG", tmp_path / "ainda_nao_existe.jsonl")
    assert registro.contar_registros() == 0


def test_contar_registros_conta_as_linhas(log_temporario):
    for i in range(3):
        registro.registrar(f"{i}.png", "Camisa", 0.4, [], "/prever")

    assert registro.contar_registros() == 3


def test_acentos_sao_preservados_no_log(log_temporario):
    """ensure_ascii=False: o log é para leitura humana, não só para máquina."""
    registro.registrar("a.png", "Calça", 0.33, [], "/prever")

    conteudo = log_temporario.read_text(encoding="utf-8")
    assert "Calça" in conteudo
