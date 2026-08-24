# Classificador de Roupas — CNN do dado ao deploy

Rede convolucional treinada no Fashion-MNIST e publicada como **serviço HTTP em
contêiner**, com endpoint de lote, registro de predições duvidosas e
observabilidade. Entrega do desafio final da disciplina *Artificial Intelligence
e Deep Learning Aplicada*.

**Aluno:** Pedro Enrique Nascimento — RM565905
**Professor:** Dr. Alexandre Miguel de Carvalho
**Entrega:** 24/08/2026 — Nível 4, Caminho C (serviço completo)

📄 **[Relatório completo → CAMINHO_C.md](CAMINHO_C.md)** · 📚 [Material da aula → AULA.md](AULA.md) · 📝 [Atividades → exercicios.md](exercicios.md)

---

## O que foi construído

O enunciado pedia quatro coisas. Cada uma vive em um arquivo:

| Requisito | Onde |
|---|---|
| `POST /prever_lote` — até 64 imagens em uma inferência | [`deploy/api.py`](deploy/api.py) |
| Registro de toda predição com confiança < 0,5 | [`deploy/registro.py`](deploy/registro.py) |
| `GET /metricas` — contagens e latências | [`deploy/metricas.py`](deploy/metricas.py) |
| Imagem Docker funcionando | [`deploy/Dockerfile`](deploy/Dockerfile) |

O serviço **não importa nada de `src/`**: depende apenas de dois artefatos que o
treino produz, `modelo_scriptado.pt` e `classes.json`. É a separação entre o
mundo da pesquisa e o mundo da produção — e é o que permite à imagem Docker
dispensar o dataset e o código de treino.

## Resultados

| Métrica | Valor |
|---|---|
| Acurácia no teste (10.000 imagens, usado uma vez) | **89,58 %** |
| Parâmetros treináveis | 98.554 |
| Acurácia pela API (64 imagens via HTTP) | 90,6 % — paridade preservada |
| Testes | 17 unitários + integração |
| Imagem Docker | 1,34 GB · `healthy` em ~25 s |

![Matriz de confusão](figuras/matriz_confusao.png)

O erro não está espalhado: calçados e calça passam de 94 %, e quase todo o
prejuízo se concentra na "parte de cima". A classe **Camisa tem revocação
0,594** — em 28×28 e em tons de cinza, gola e botão não sobrevivem à resolução.

## Três medições que contrariaram a expectativa

Esta é a parte que interessa, e está detalhada no [relatório](CAMINHO_C.md):

1. **Lote não acelerou a inferência.** Com 64 imagens, o ganho por imagem foi
   0,9× — nenhum. Em CPU, com 98 mil parâmetros, o gargalo já é a aritmética das
   convoluções, e o PyTorch já paraleliza um forward único entre os núcleos.
2. **Mas o endpoint se justifica assim mesmo:** ponta a ponta ele é **5,3× mais
   rápido no host e 7,2× pelo contêiner** — por eliminar 63 viagens de rede, 63
   handshakes e 63 ciclos de parsing. O gargalo é o transporte, não o modelo.
3. **O limiar de confiança quase não detecta erro.** Em 64 imagens sinalizou 4, e
   só 1 delas estava errada; dos 6 erros, escapou 5. Os 12 piores erros do
   conjunto de teste têm todos entre 99 % e 100 % de confiança.

## Como rodar

```bash
pip install -r requirements.txt

python src/train.py --epocas 12     # ~12 min em CPU
python src/evaluate.py              # métricas, matriz de confusão
python src/export_model.py          # gera outputs/modelo_scriptado.pt

python -m uvicorn deploy.api:app --port 8000
```

Depois abra <http://127.0.0.1:8000> (página de teste) ou `/docs` (Swagger).

| Endpoint | O que faz |
|---|---|
| `GET /` | página de teste — imagem única, lote e métricas |
| `GET /saude` | health check |
| `POST /prever` | uma imagem → top-3 classes |
| `POST /prever_lote` | até 64 imagens em uma inferência |
| `GET /metricas` | requisições, latências, erros, baixa confiança |

### Testes

```bash
python -m pytest deploy/test_deploy.py -v    # 17 unitários, ~0,2 s
python deploy/testar_api.py --n 64           # integração, com servidor de pé
```

### Docker

```bash
docker build -t cnn-roupas -f deploy/Dockerfile .
```

```powershell
docker run -d --name cnn-roupas -p 8000:8000 -v "${PWD}\outputs:/app/outputs" cnn-roupas
```

O volume preserva o log de baixa confiança entre execuções — sem ele, o histórico
que alimentaria o retreino é descartado a cada `docker run`.

## Organização

```
├── README.md            <- esta capa
├── CAMINHO_C.md         <- relatório da entrega
├── AULA.md              <- material original da aula (Prof. Alexandre)
├── exercicios.md        <- atividades e rubrica
├── roteiro_demo.md      <- roteiro da apresentação
├── src/                 <- pesquisa: dados, modelo, treino, avaliação, exportação
├── deploy/              <- produção: API, métricas, registro, testes, Dockerfile
├── figuras/             <- imagens usadas no relatório
├── data/                <- dataset (baixado automaticamente, fora do git)
└── outputs/             <- pesos, gráficos e métricas (gerados, fora do git)
```

`data/` e `outputs/` não são versionados: tudo ali é reproduzível a partir do
código, graças à semente fixa em `src/config.py`. As figuras que o relatório usa
foram promovidas a `figuras/` justamente por isso — um relatório cujas imagens só
existem na máquina de quem treinou não é um relatório.
