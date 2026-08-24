"""
api.py — ETAPA 7 (parte B): servir o modelo como uma API web
--------------------------------------------------------------

Colocar em produção significa transformar o modelo em um SERVIÇO que qualquer
aplicação (site, app, outro backend) consegue chamar por HTTP.

Repare em três decisões de engenharia importantes:

1. Este arquivo NÃO importa nada de src/. Ele depende apenas de dois artefatos
   produzidos pelo treino: `modelo_scriptado.pt` e `classes.json`. É assim que
   se separa o mundo da pesquisa do mundo da produção.

2. O modelo é carregado UMA VEZ, quando o servidor sobe — nunca a cada
   requisição. Carregar por requisição é o erro de desempenho mais comum em
   deploy de ML.

3. As constantes de pré-processamento estão duplicadas aqui de propósito, com
   um aviso: elas TÊM que ser idênticas às do treino. Em um projeto real você
   as salvaria em um arquivo de metadados junto ao modelo.

--- Extensões do Caminho C (desafio final) ---------------------------------

    POST /prever_lote   classifica várias imagens em UMA passada pelo modelo
    GET  /metricas      contagem de requisições, latências e erros

Toda predição com confiança abaixo de 0,5 é registrada em arquivo
(deploy/registro.py) — são as candidatas naturais a rotulagem manual e retreino.

Como rodar (a partir da pasta cnn/):
    pip install fastapi "uvicorn[standard]" python-multipart pillow
    python -m uvicorn deploy.api:app --reload --port 8000

Depois abra http://127.0.0.1:8000  (formulário de teste)
             http://127.0.0.1:8000/docs  (documentação interativa Swagger)
"""

import io
import json
import time
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from PIL import Image, ImageOps

# Os módulos auxiliares vivem ao lado deste arquivo. O jeito documentado de
# subir o serviço é `uvicorn deploy.api:app` a partir de cnn/, e nesse caso o
# pacote é `deploy`. O fallback cobre quem rodar de dentro da pasta deploy/.
try:
    from deploy import registro
    from deploy.metricas import RegistroMetricas
except ImportError:  # conveniência de execução, não um caminho de produção
    import registro
    from metricas import RegistroMetricas

# --- constantes que PRECISAM bater com o treino ----------------------------
TAMANHO = 28
MEDIA = 0.2860
DESVIO = 0.3530

# --- limites de entrada ----------------------------------------------------
# Todo endpoint público precisa de limite. Sem isso, um upload de 2 GB ou um
# lote de 10.000 imagens derruba o serviço — e não é preciso má-fé para isso
# acontecer, basta um cliente com um laço errado.
MAX_BYTES_IMAGEM = 5 * 1024 * 1024      # 5 MB por imagem
MAX_ARQUIVOS_LOTE = 64                  # imagens por requisição em /prever_lote

RAIZ = Path(__file__).resolve().parents[1]
CAMINHO_MODELO = RAIZ / "outputs" / "modelo_scriptado.pt"
CAMINHO_CLASSES = RAIZ / "outputs" / "classes.json"

modelo = None
classes: list[str] = []
metricas = RegistroMetricas()


@asynccontextmanager
async def ciclo_de_vida(app: FastAPI):
    """Carrega o modelo uma única vez, na subida do servidor.

    O que vem antes do `yield` roda no startup; o que vem depois, no shutdown
    (fechar conexões, liberar recursos).
    """
    global modelo, classes
    if not CAMINHO_MODELO.exists():
        raise RuntimeError(
            f"Modelo não encontrado em {CAMINHO_MODELO}.\n"
            "Rode antes:  python src/train.py  e  python src/export_model.py")
    modelo = torch.jit.load(str(CAMINHO_MODELO), map_location="cpu")
    modelo.eval()
    classes = json.loads(CAMINHO_CLASSES.read_text(encoding="utf-8"))
    print(f"[startup] modelo carregado | {len(classes)} classes")

    # Aquecimento: a PRIMEIRA inferência de um modelo TorchScript é ordens de
    # grandeza mais lenta que as seguintes — medimos ~115 ms contra ~0,7 ms —
    # porque o runtime ainda está especializando o grafo e alocando buffers.
    # Sem isto, o primeiro usuário real paga essa conta. Gastamos alguns
    # milissegundos aqui, ANTES de o health check começar a responder "ok" e o
    # orquestrador liberar tráfego para esta instância.
    inicio_aquecimento = time.perf_counter()
    with torch.no_grad():
        modelo(torch.zeros(1, 1, TAMANHO, TAMANHO))
    print(f"[startup] modelo aquecido em "
          f"{(time.perf_counter() - inicio_aquecimento) * 1000:.1f} ms")
    print(f"[startup] baixa confiança < {registro.LIMITE_CONFIANCA} "
          f"-> {registro.CAMINHO_LOG}")
    yield
    print("[shutdown] encerrando serviço")


app = FastAPI(
    title="Classificador de Roupas (CNN)",
    description="Serviço de inferência da CNN treinada no FashionMNIST",
    version="2.0.0",
    lifespan=ciclo_de_vida,
)


def preprocessar(bytes_imagem: bytes, inverter: bool = False) -> torch.Tensor:
    """bytes -> tensor (1,1,28,28). Mesma receita do treino, sem torchvision."""
    imagem = Image.open(io.BytesIO(bytes_imagem)).convert("L")
    if inverter:
        imagem = ImageOps.invert(imagem)
    imagem = imagem.resize((TAMANHO, TAMANHO))

    # bytearray (e não bytes) porque torch.frombuffer exige um buffer gravável
    bruto = torch.frombuffer(bytearray(imagem.tobytes()), dtype=torch.uint8)
    tensor = bruto.float().reshape(1, 1, TAMANHO, TAMANHO) / 255.0  # = ToTensor()
    return (tensor - MEDIA) / DESVIO                                # = Normalize()


def inferir(lote: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Roda o modelo sobre um lote (N,1,28,28) e devolve (probabilidades, ms).

    `torch.no_grad()` é obrigatório: sem ele o PyTorch monta o grafo de
    derivadas a cada requisição, gastando memória e tempo à toa. O modelo já
    está em `eval()` desde o startup — dropout desligado, BatchNorm congelado.
    """
    inicio = time.perf_counter()
    with torch.no_grad():
        probabilidades = torch.softmax(modelo(lote), dim=1)
    return probabilidades, (time.perf_counter() - inicio) * 1000


def montar_resultado(probabilidades: torch.Tensor, nome_arquivo: str,
                     endpoint: str) -> dict:
    """Converte um vetor de probabilidades no JSON de resposta.

    É aqui também que a predição duvidosa vai para o arquivo de baixa
    confiança: um ponto único por onde toda predição passa, seja ela individual
    ou parte de um lote. Espalhar essa regra pelos endpoints garantiria que um
    dia alguém acrescentasse um endpoint novo e esquecesse o registro.
    """
    # topk devolve os 3 maiores JÁ ORDENADOS do maior para o menor, então
    # valores[0] é a confiança da predição — não é preciso um max() à parte.
    valores, indices = probabilidades.topk(3)
    # classes[i] indexa uma lista Python com um tensor 0-d: funciona porque
    # torch implementa __index__. `.item()` é obrigatório no valor, senão o
    # JSON receberia um tensor e a serialização quebraria.
    top3 = [{"classe": classes[i], "probabilidade": round(v.item(), 4)}
            for v, i in zip(valores, indices)]
    confianca = valores[0].item()
    duvidosa = registro.e_baixa_confianca(confianca)

    if duvidosa:
        registro.registrar(arquivo=nome_arquivo, predicao=classes[indices[0]],
                           confianca=confianca, top3=top3, endpoint=endpoint)
        metricas.registrar_baixa_confianca()

    return {
        "arquivo": nome_arquivo,
        "predicao": classes[indices[0]],
        "confianca": round(confianca, 4),
        "baixa_confianca": duvidosa,
        "top3": top3,
    }


async def ler_upload(arquivo: UploadFile) -> bytes:
    """Valida tipo e tamanho ANTES de gastar CPU decodificando a imagem."""
    # A ordem das três validações não é arbitrária. O content_type vem no
    # cabeçalho e custa zero — barra o arquivo errado antes de qualquer I/O. O
    # tamanho só pode ser conferido DEPOIS de ler, porque UploadFile não expõe
    # o tamanho de antemão. E a decodificação da imagem, que é a parte cara,
    # acontece só depois que ambas passaram.
    if not arquivo.content_type or not arquivo.content_type.startswith("image/"):
        raise ValueError("Envie um arquivo de imagem.")
    conteudo = await arquivo.read()
    if not conteudo:
        raise ValueError("Arquivo vazio.")
    if len(conteudo) > MAX_BYTES_IMAGEM:
        raise ValueError(
            f"Imagem maior que o limite de {MAX_BYTES_IMAGEM // (1024 * 1024)} MB.")
    return conteudo


@app.get("/saude")
def saude():
    """Health check — todo serviço em produção precisa de um.

    É este endpoint que o orquestrador (Docker, Kubernetes, load balancer)
    consulta para decidir se a instância está viva e pode receber tráfego.
    """
    return {"status": "ok", "modelo_carregado": modelo is not None,
            "n_classes": len(classes)}


@app.get("/metricas")
def obter_metricas():
    """Contagem de requisições, latências e erros acumulados desde a subida.

    Separamos a latência do handler completo da latência só do modelo, porque
    só a comparação entre as duas diz onde otimizar. Neste serviço a inferência
    (~0,64 ms) custa o dobro do pré-processamento (~0,32 ms) — mas as duas
    somadas são ruído perto do custo de uma requisição HTTP. Quem olha só o
    tempo do modelo conclui que o serviço é rápido e não entende por que o
    cliente reclama.
    """
    resumo = metricas.resumo()
    resumo["baixa_confianca"] = {
        "limite": registro.LIMITE_CONFIANCA,
        "nesta_execucao": resumo.pop("predicoes_baixa_confianca"),
        "total_no_arquivo": registro.contar_registros(),
        "arquivo": str(registro.CAMINHO_LOG),
    }
    return resumo


@app.post("/prever")
async def prever(arquivo: UploadFile = File(...), inverter: bool = False):
    """Recebe uma imagem e devolve as 3 classes mais prováveis."""
    inicio = time.perf_counter()
    try:
        conteudo = await ler_upload(arquivo)
        tensor = preprocessar(conteudo, inverter)
    except ValueError as e:
        # Erro NOSSO, de validação: a mensagem foi escrita para o cliente ler
        # ("Arquivo vazio.", "Imagem maior que o limite de 5 MB.") e vai inteira.
        metricas.registrar_erro("/prever")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        # Erro de TERCEIRO: o PIL não conseguiu decodificar. A mensagem é
        # prefixada para o cliente saber de onde veio, e continua sendo 400 —
        # o arquivo é que está ruim, o serviço está bem. Um 500 aqui faria o
        # orquestrador achar que a instância está doente e reiniciá-la.
        metricas.registrar_erro("/prever")
        raise HTTPException(status_code=400, detail=f"Imagem inválida: {e}")

    probabilidades, ms_inferencia = inferir(tensor)
    resultado = montar_resultado(probabilidades[0], arquivo.filename or "sem_nome",
                                 endpoint="/prever")

    ms_total = (time.perf_counter() - inicio) * 1000
    metricas.registrar_requisicao("/prever", ms_total, ms_inferencia, n_imagens=1)

    resultado["tempo_inferencia_ms"] = round(ms_inferencia, 2)
    resultado["tempo_total_ms"] = round(ms_total, 2)
    return resultado


@app.post("/prever_lote")
async def prever_lote(arquivos: list[UploadFile] = File(...),
                      inverter: bool = False):
    """Classifica várias imagens em UMA ÚNICA passada pelo modelo.

    Por que este endpoint existe — e por que NÃO é pelo motivo que parece.

    A hipótese natural é que empilhar N imagens em um tensor (N,1,28,28) tornaria
    a inferência mais barata por imagem, pagando uma vez só o custo fixo de
    invocação. A medição desmentiu: com 64 imagens o ganho por imagem foi 0,9x,
    isto é, nenhum. Em CPU, com uma rede de 98 mil parâmetros, o gargalo já é a
    aritmética das convoluções — e o PyTorch já paraleliza um forward único
    entre os núcleos. Batching não reduz o total de operações. (Em GPU a
    conclusão seria oposta: lá o paralelismo fica ocioso com uma imagem só.)

    O ganho real, medido no cliente, é de 5x a 7x — e vem de eliminar N-1
    viagens de rede, handshakes e ciclos de parsing de multipart. O transporte
    é o gargalo, não o modelo.

    Decisão de projeto: SUCESSO PARCIAL. Se uma imagem do lote estiver
    corrompida, as outras continuam sendo classificadas e a que falhou volta com
    `ok: false` e o motivo. Rejeitar o lote inteiro por causa de um arquivo ruim
    é o comportamento errado para processamento em massa.
    """
    inicio = time.perf_counter()

    if not arquivos:
        metricas.registrar_erro("/prever_lote")
        raise HTTPException(status_code=400, detail="Nenhum arquivo enviado.")
    if len(arquivos) > MAX_ARQUIVOS_LOTE:
        metricas.registrar_erro("/prever_lote")
        raise HTTPException(
            status_code=413,
            detail=f"Lote de {len(arquivos)} imagens excede o limite de "
                   f"{MAX_ARQUIVOS_LOTE}. Divida em requisições menores.")

    tensores: list[torch.Tensor] = []
    nomes: list[str] = []
    falhas: list[dict] = []

    for arquivo in arquivos:
        nome = arquivo.filename or "sem_nome"
        try:
            conteudo = await ler_upload(arquivo)
            tensores.append(preprocessar(conteudo, inverter))
            nomes.append(nome)
        except ValueError as e:
            falhas.append({"arquivo": nome, "ok": False, "erro": str(e)})
        except Exception as e:
            falhas.append({"arquivo": nome, "ok": False,
                           "erro": f"Imagem inválida: {e}"})

    if not tensores:
        metricas.registrar_erro("/prever_lote")
        raise HTTPException(status_code=400,
                            detail="Nenhuma das imagens enviadas pôde ser lida.")

    # cat e NÃO stack: cada tensor já sai de preprocessar() com a dimensão de
    # lote, no formato (1,1,28,28). `cat` os emenda ao longo dessa dimensão e dá
    # (N,1,28,28); `stack` criaria uma dimensão nova e entregaria (N,1,1,28,28)
    # ao modelo. É o erro clássico de empilhamento, e ele explode no forward.
    lote = torch.cat(tensores, dim=0)          # (N, 1, 28, 28)
    probabilidades, ms_inferencia = inferir(lote)

    resultados = [
        {**montar_resultado(probabilidades[i], nome, endpoint="/prever_lote"),
         "ok": True}
        for i, nome in enumerate(nomes)
    ]
    resultados.extend(falhas)

    ms_total = (time.perf_counter() - inicio) * 1000
    metricas.registrar_requisicao("/prever_lote", ms_total, ms_inferencia,
                                  n_imagens=len(tensores))

    return {
        "n_recebidos": len(arquivos),
        "n_processados": len(tensores),
        "n_falhas": len(falhas),
        "tempo_inferencia_lote_ms": round(ms_inferencia, 2),
        "tempo_inferencia_por_imagem_ms": round(ms_inferencia / len(tensores), 3),
        "tempo_total_ms": round(ms_total, 2),
        "resultados": resultados,
    }


PAGINA_HTML = """
<!doctype html><html lang="pt-br"><meta charset="utf-8">
<title>Classificador de Roupas</title>
<style>
 body{font-family:system-ui,sans-serif;max-width:720px;margin:3rem auto;padding:0 1rem;color:#18181b}
 h1{margin-bottom:.2rem}
 .sub{color:#71717a;margin-top:0}
 section{border:1px solid #e4e4e7;border-radius:10px;padding:1.2rem;margin-top:1.5rem}
 h2{font-size:1rem;margin:0 0 .8rem;text-transform:uppercase;letter-spacing:.05em;color:#52525b}
 pre{white-space:pre-wrap;background:#f4f4f5;padding:1rem;border-radius:8px;margin-top:1rem;
     max-height:340px;overflow:auto;font-size:.85rem}
 button{padding:.6rem 1.2rem;border:0;border-radius:6px;background:#2563eb;color:#fff;cursor:pointer}
 button:hover{background:#1d4ed8}
 label{margin-left:.6rem;font-size:.9rem}
 a{color:#2563eb}
</style>
<h1>Classificador de Roupas — CNN</h1>
<p class="sub">Fashion-MNIST · 10 classes · <a href="/docs">documentação Swagger</a></p>

<section>
  <h2>Imagem única — POST /prever</h2>
  <p>Envie uma imagem (idealmente uma peça de roupa clara sobre fundo escuro).</p>
  <input type="file" id="arq" accept="image/*">
  <label><input type="checkbox" id="inv"> inverter cores</label>
  <button onclick="enviar()">Classificar</button>
  <pre id="saida">aguardando...</pre>
</section>

<section>
  <h2>Lote — POST /prever_lote</h2>
  <p>Selecione várias imagens de uma vez (limite de 64). Todas passam pelo
     modelo em uma única inferência.</p>
  <input type="file" id="arqs" accept="image/*" multiple>
  <label><input type="checkbox" id="invLote"> inverter cores</label>
  <button onclick="enviarLote()">Classificar lote</button>
  <pre id="saidaLote">aguardando...</pre>
</section>

<section>
  <h2>Observabilidade — GET /metricas</h2>
  <button onclick="verMetricas()">Atualizar métricas</button>
  <pre id="saidaMetricas">aguardando...</pre>
</section>

<script>
function mostrar(id, dados){
  document.getElementById(id).textContent = JSON.stringify(dados, null, 2);
}
async function enviar(){
  const f = document.getElementById('arq').files[0];
  if(!f){ document.getElementById('saida').textContent = 'Selecione um arquivo.'; return; }
  const fd = new FormData(); fd.append('arquivo', f);
  const inv = document.getElementById('inv').checked;
  document.getElementById('saida').textContent = 'processando...';
  const r = await fetch('/prever?inverter=' + inv, {method:'POST', body: fd});
  mostrar('saida', await r.json());
}
async function enviarLote(){
  const fs = document.getElementById('arqs').files;
  if(!fs.length){ document.getElementById('saidaLote').textContent = 'Selecione ao menos um arquivo.'; return; }
  const fd = new FormData();
  for(const f of fs){ fd.append('arquivos', f); }
  const inv = document.getElementById('invLote').checked;
  document.getElementById('saidaLote').textContent = 'processando ' + fs.length + ' imagens...';
  const r = await fetch('/prever_lote?inverter=' + inv, {method:'POST', body: fd});
  mostrar('saidaLote', await r.json());
}
async function verMetricas(){
  const r = await fetch('/metricas');
  mostrar('saidaMetricas', await r.json());
}
</script></html>
"""


@app.get("/", response_class=HTMLResponse)
def pagina_teste():
    """Página mínima para demonstração em sala, sem precisar de Postman/curl."""
    return PAGINA_HTML
