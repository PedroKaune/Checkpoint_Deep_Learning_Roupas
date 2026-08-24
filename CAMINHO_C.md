# Caminho C — Serviço completo

**Disciplina:** Artificial Intelligence e Deep Learning Aplicada
**Professor:** Dr. Alexandre Miguel de Carvalho
**Aluno:** Pedro Enrique Nascimento — RM565905
**Entrega:** 24/08/2026 — Nível 4, Caminho C

> Desafio final da disciplina. Estende o serviço da ETAPA 7 com endpoint de
> lote, registro de predições duvidosas, observabilidade e contêiner Docker.
> A aula original está no [README.md](README.md); as atividades, em
> [exercicios.md](exercicios.md).

## O que foi acrescentado

| Requisito do enunciado | Onde está |
|---|---|
| (i) `POST /prever_lote` | [deploy/api.py](deploy/api.py) → `prever_lote()` |
| (ii) Registro de toda predição com confiança < 0,5 | [deploy/registro.py](deploy/registro.py) |
| (iii) `GET /metricas` com contagem e latência média | [deploy/metricas.py](deploy/metricas.py) + `obter_metricas()` |
| (iv) Imagem Docker funcionando | [deploy/Dockerfile](deploy/Dockerfile) |

Arquivos novos:

```
deploy/
├── api.py           <- estendido: /prever_lote, /metricas, validação de entrada
├── metricas.py      <- NOVO: acumulador thread-safe de contagens e latências
├── registro.py      <- NOVO: log JSONL de predições de baixa confiança
├── test_deploy.py   <- NOVO: 17 testes unitários dos módulos acima
├── testar_api.py    <- estendido: testa os três endpoints e compara latências
└── Dockerfile       <- estendido: copia os módulos novos, declara volume
```

O `api.py` continua **sem importar nada de `src/`**. A separação entre pesquisa
e produção que o professor estabeleceu na ETAPA 7 foi mantida: o serviço
depende apenas de `modelo_scriptado.pt` e `classes.json`.

---

## Decisões de projeto

### 1. Por que um endpoint de lote é mais rápido — e por que NÃO é pelo motivo óbvio

A hipótese inicial era a de sempre: empilhar N imagens em um tensor
`(N, 1, 28, 28)` faria o modelo pagar uma vez só o custo fixo de invocação, e a
inferência ficaria mais barata por imagem. **A medição não confirmou isso.**

| Lote | Inferência individual (mediana) | Inferência em lote | Ganho |
|---|---|---|---|
| 20 imagens | 0,795 ms/img | 0,579 ms/img | 1,4× |
| 64 imagens | 0,880 ms/img | 0,957 ms/img | **0,9× — nenhum** |

Com 64 imagens o lote ficou até levemente *mais lento* por imagem. O motivo é
que em CPU, com uma rede de 98 mil parâmetros, o gargalo já é a aritmética das
convoluções, não o overhead de despacho — e o PyTorch já paraleliza um único
forward entre os núcleos. Batching não reduz o total de operações. Em GPU a
conclusão seria oposta: lá o paralelismo fica ocioso com uma imagem só.

**O ganho real está em outro lugar** — no custo de HTTP, medido no cliente:

| 64 imagens, ponta a ponta | Servidor local | No contêiner |
|---|---|---|
| 64 requisições individuais | 396,8 ms (6,20 ms/img) | 1406,0 ms (21,97 ms/img) |
| 1 requisição em lote | 74,4 ms (1,16 ms/img) | 194,3 ms (3,04 ms/img) |
| **Ganho** | **5,3×** | **7,2×** |

O contêiner é ~3,5× mais lento por requisição — custo do encaminhamento de
portas do Docker Desktop no Windows, que atravessa a VM Linux. Note que isso
*aumenta* o ganho do lote (7,2× contra 5,3×): quanto mais cara a viagem de
rede, mais vale eliminá-la. Confirma o diagnóstico — o gargalo é o transporte,
não o modelo.

Ou seja: o endpoint de lote se justifica, mas por **eliminar 63 viagens de
rede, 63 handshakes e 63 ciclos de parsing de multipart** — não por acelerar a
rede neural. Otimizar o modelo aqui seria otimizar a parte errada do sistema.

> **Condição da medição:** todos os tempos desta seção foram medidos com a
> máquina ociosa. Repetindo o mesmo teste com a CPU disputada por outros
> processos, a mediana individual saltou de 0,88 ms para 7,9 ms e o "ganho" do
> lote virou 6,9× — o lote paga o custo fixo uma vez, então sofre menos com a
> contenção. Número de latência sem a condição em que foi obtido não significa
> nada; por isso a mediana, e não a média, é a estatística usada aqui.

### 2. Sucesso parcial no lote

Se uma das imagens do lote estiver corrompida, **as outras continuam sendo
classificadas**. A que falhou volta com `ok: false` e o motivo:

```json
{"arquivo": "quebrada.png", "ok": false, "erro": "Imagem inválida: cannot identify image file"}
```

Derrubar um lote de 64 imagens por causa de um arquivo ruim é o comportamento
errado para processamento em massa — o cliente teria de descobrir sozinho qual
das 64 causou o problema e reenviar todas.

### 3. O registro de baixa confiança é escrito em um ponto único

A regra "confiança < 0,5 vai para o arquivo" vive dentro de
`montar_resultado()`, por onde **toda** predição passa — individual ou em lote.
Se estivesse duplicada nos dois endpoints, o terceiro endpoint que alguém
acrescentasse amanhã esqueceria o registro.

### 4. Falha ao registrar não derruba a predição

O cliente pediu uma classificação e ela funcionou. Perder o log por disco cheio
é ruim; devolver erro 500 ao usuário por causa disso é pior. O erro **não é
engolido em silêncio**: vai para o log do servidor via `logging.warning` e o
`registrar()` devolve `False`. Há teste cobrindo esse caminho.

### 5. Formato JSON Lines

Um objeto JSON por linha, em modo *append*:

```json
{"instante": "2026-08-24T18:03:11+00:00", "endpoint": "/prever", "arquivo": "foto.png", "predicao": "Camisa", "confianca": 0.4212, "limite": 0.5, "top3": [...]}
```

- Não precisa reescrever o arquivo a cada gravação.
- Cada linha é independente: sobrevive a um processo morto no meio da escrita.
- `pandas.read_json(caminho, lines=True)` lê o histórico inteiro para análise.

Esse arquivo é o insumo do retreino: predições de baixa confiança quase sempre
significam imagem fora do domínio de treino, e são as candidatas naturais a
rotulagem manual.

### 6. Duas latências, não uma

O `/metricas` separa **`requisicao_completa`** (handler inteiro: ler upload,
decodificar PNG, redimensionar, normalizar, inferir) de **`somente_inferencia`**
(só o forward do modelo), porque só a comparação entre as duas diz onde vale
otimizar.

Medição isolada, mediana de 300 repetições sobre a mesma imagem:

| Etapa | Tempo |
|---|---|
| Pré-processamento (PIL + normalizar) | 0,319 ms |
| Inferência (forward do modelo) | **0,638 ms** — 2× mais caro |

A intuição comum diz que em modelos pequenos o pré-processamento domina. **Aqui
não domina**: a rede custa o dobro. Mas as duas etapas somadas dão menos de
1 ms, contra ~6 ms de uma requisição HTTP no host e ~22 ms através do
contêiner. Nenhuma das duas é o gargalo — o transporte é. É exatamente para
descobrir isso que se instrumenta **antes** de otimizar.

### 7. O acesso às métricas é protegido por Lock

`contador += 1` não é atômico em Python: duas requisições simultâneas podem ler
o mesmo valor e escrever o mesmo resultado, perdendo uma contagem. É um bug que
não aparece em teste manual e aparece em produção. Há um teste com 8 threads ×
200 incrementos verificando que nenhuma contagem se perde.

### 8. Todo endpoint público tem limite

`MAX_BYTES_IMAGEM = 5 MB` e `MAX_ARQUIVOS_LOTE = 64`. Sem limite, um upload de
2 GB ou um lote de 10.000 imagens derruba o serviço — e não é preciso má-fé
para isso acontecer, basta um cliente com um laço errado. A validação acontece
**antes** de decodificar a imagem, para não gastar CPU com o que vai ser
rejeitado.

### 9. Limitação assumida do `/metricas`

O registro vive na memória do processo. Reiniciar o contêiner zera os números,
e com várias réplicas cada uma teria a sua própria contagem. Em produção de
verdade isso vira um exportador Prometheus. O contador de baixa confiança
contorna parcialmente a limitação lendo o total acumulado do arquivo
(`total_no_arquivo`), que sobrevive ao reinício desde que haja volume montado.

---

## Como rodar

### 1. Ambiente

```bash
pip install -r requirements.txt
```

### 2. Treinar e exportar (produz os artefatos que o serviço consome)

```bash
python src/train.py --epocas 12     # ~7 min em CPU
python src/evaluate.py              # métricas, matriz de confusão
python src/export_model.py          # gera outputs/modelo_scriptado.pt
```

### 3. Subir o serviço

```bash
python -m uvicorn deploy.api:app --port 8000
```

| Endpoint | O que faz |
|---|---|
| `GET /` | Página de teste (imagem única, lote e métricas) |
| `GET /docs` | Swagger interativo |
| `GET /saude` | Health check |
| `POST /prever` | Uma imagem → top-3 classes |
| `POST /prever_lote` | Até 64 imagens em uma inferência |
| `GET /metricas` | Requisições, latências, erros, baixa confiança |

### 4. Testes

```bash
python -m pytest deploy/test_deploy.py -v    # 17 testes unitários, ~0,2 s
python deploy/testar_api.py --n 20           # fumaça: servidor de pé responde
python deploy/testar_api.py --n 64           # paridade: amostra grande o bastante
```

O `--n 20` é teste de fumaça — 20 imagens não estimam acurácia. O número que
vale comparar com o `evaluate.py` é o de `--n 64` (ver "Paridade de
pré-processamento" abaixo). O `--n 64` também é o que exercita o limite de lote.

### 5. Docker

```bash
docker build -t cnn-roupas -f deploy/Dockerfile .
```

```powershell
# Windows / PowerShell
docker run -d --name cnn-roupas -p 8000:8000 -v "${PWD}\outputs:/app/outputs" cnn-roupas
```

```bash
# Linux / macOS
docker run -d --name cnn-roupas -p 8000:8000 -v "$(pwd)/outputs:/app/outputs" cnn-roupas
```

O volume preserva o log de baixa confiança entre execuções — sem ele, o
histórico que alimentaria o retreino é descartado a cada `docker run`.

Verificar que subiu:

```bash
docker logs cnn-roupas                                   # deve mostrar o aquecimento
docker inspect --format '{{.State.Health.Status}}' cnn-roupas   # healthy
python deploy/testar_api.py --n 20 --url http://127.0.0.1:8000
```

---

## Resultados medidos

Treino executado nesta máquina: 12 épocas, semente 42, CPU, ~60 s/época.

### Modelo

| Métrica | Este treino | Referência do professor |
|---|---|---|
| Acurácia de validação (melhor época) | 89,93 % (época 12) | 90,03 % |
| Acurácia no teste (`evaluate.py`) | **89,58 %** | 89,57 % |
| Perda no teste | 0,2760 | 0,2772 |
| Classe mais difícil | Camisa, F1 = 0,665 | Camisa, F1 = 0,663 |
| Parâmetros treináveis | 98.554 | 98.554 |

A reprodução é praticamente exata — efeito da semente fixa em `config.py`.

### Curvas de treino — o diagnóstico

![Curvas de perda e acurácia ao longo das 12 épocas](figuras/curvas_treino.png)

O que salta aos olhos: **a validação vai melhor que o treino nas 12 épocas**
(89,9 % contra 87,6 % na última; perda 0,269 contra 0,338). Numa primeira
leitura parece erro de particionamento — o modelo não deveria ir melhor no que
nunca viu. Não é erro, e a explicação está no `data.py` e no `model.py`:

- **O treino é medido sobre dados aumentados.** `RandomHorizontalFlip`,
  `RandomCrop(padding=2)` e `RandomRotation(8°)` valem só para a transformação
  de treino; a validação vê a imagem limpa. O modelo está sendo cobrado numa
  tarefa mais difícil do que aquela em que é avaliado.
- **O dropout (0,3) está ativo no treino e desligado no `eval()`.** Na
  validação a rede inteira responde; no treino, 30 % dos neurônios da camada
  densa estão desligados a cada passo.

Esse padrão é o **oposto** de overfitting, e é isso que o gráfico da esquerda
prova: as duas perdas caem juntas até o fim, sem a divergência clássica em que a
perda de validação começa a subir enquanto a de treino continua caindo. O
`early stopping` (paciência de 3 épocas) **nunca foi acionado**, e a melhor
época foi a **última (12)** — o treino terminou porque as épocas acabaram, não
porque o modelo parou de aprender.

Diagnóstico honesto: com esta configuração o modelo está levemente
**subajustado**, não superajustado. Havia ganho disponível em treinar mais
épocas, ou em reduzir a regularização. A escolha de parar em 12 foi de orçamento
de tempo (~60 s por época em CPU), não de convergência — e isso deve ser dito,
em vez de apresentar 89,58 % como se fosse um teto do método.

### Matriz de confusão — onde os 10,4 % de erro se concentram

![Matriz de confusão normalizada por linha](figuras/matriz_confusao.png)

A matriz não mostra erro espalhado: mostra **três grupos que quase não se
confundem entre si** e um deles concentrando quase todo o prejuízo.

| Grupo | Classes | Acerto |
|---|---|---|
| Calçados | Sandália, Tênis, Bota | 94 – 98 % |
| Objetos de silhueta única | Calça, Bolsa | 98 % |
| **Parte de cima** | Camiseta/Top, Pulôver, Vestido, Casaco, **Camisa** | 59 – 93 % |

O buraco é a **Camisa: revocação 0,594** — o modelo encontra pouco mais da
metade delas. Das 1.000 camisas do teste, 406 foram para outra classe, e **353
delas (87 %) foram para apenas três**: camiseta, casaco e pulôver. As maiores
confusões de todo o conjunto de teste:

| Confusão (verdadeiro → previsto) | Casos |
|---|---|
| Camisa → Camiseta/Top | 180 |
| Camisa → Casaco | 103 |
| Camisa → Pulôver | 70 |
| Pulôver → Camisa | 65 |
| Casaco → Pulôver | 56 |
| Bota → Tênis | 54 |

A assimetria da Camisa é o dado mais informativo: **precisão 0,755 contra
revocação 0,594**. Quando o modelo diz "camisa", costuma acertar; o problema é
que ele quase não diz. É o comportamento de uma classe que perdeu a disputa pelo
mesmo território — em 28×28 e em tons de cinza, o que distingue uma camisa de
uma camiseta (gola, botões, punho, textura do tecido) simplesmente **não
sobrevive à resolução**. Não é falta de capacidade da rede: é falta de
informação na entrada.

Isso delimita o que adiantaria fazer. Mais parâmetros ou mais épocas atacam a
parte errada; o que atacaria a causa é **mais resolução** (64×64 preservaria a
gola), **cor** (camisas sociais têm padrões que pulôveres não têm) ou, se a
aplicação permitir, **fundir camisa e camiseta em uma classe só** — decisão de
produto, não de modelo.

### Os erros que o modelo comete com 100 % de confiança

![Os 12 erros de maior confiança do conjunto de teste](figuras/erros_teste.png)

Este é o gráfico que conversa diretamente com a parte de deploy. São os **12
erros de maior confiança** do conjunto de teste, e todos estão entre **99 % e
100 %**. Três coisas aparecem aqui:

1. **Ambiguidade real de rótulo.** A primeira imagem é uma peça longa rotulada
   `Camiseta/Top` e prevista `Vestido` com 100 %. Um humano erraria também.
2. **Subtipos de calçado.** Sandália ↔ tênis ↔ bota trocados com 99 %, embora a
   matriz mostre esse grupo como o mais fácil. Os poucos erros que restam ali
   são os mais confiantes de todos.
3. **Uma amostra degenerada.** A imagem rotulada `Camiseta/Top` na segunda
   linha é praticamente ruído — nenhum modelo classificaria aquilo, e nenhum
   deveria ser cobrado por isso.

A conclusão que importa para produção: **os piores erros do modelo são também os
mais confiantes**. É exatamente por isso que, no serviço, o limiar de 0,5 pegou
só 1 dos 6 erros (ver "O que o limiar de confiança NÃO pega"). Confiança alta
não é evidência de acerto — é a forma que o softmax assume depois do treino.

### Paridade de pré-processamento (o teste que importa no deploy)

| Origem da métrica | Acurácia |
|---|---|
| `evaluate.py` (10.000 imagens, tensores direto do dataset) | 89,58 % |
| API `/prever` (20 imagens, PNG por HTTP) | 20/20 = 100 % |
| API `/prever_lote` (mesmas 20 imagens) | 20/20 = 100 % |
| API `/prever` (64 imagens) | 58/64 = **90,6 %** |
| API `/prever_lote` (mesmas 64 imagens) | 58/64 = **90,6 %** |

Nenhuma queda: o pré-processamento reimplementado no servidor
(`PIL` + `torch.frombuffer`, sem torchvision) é equivalente ao do treino. Se
tivesse divergido, a acurácia da API despencaria enquanto o `evaluate.py`
continuaria bonito — **o erro silencioso mais comum em produção de visão
computacional**.

Com 20 imagens, o 100 % não prova acurácia nenhuma — a amostra é pequena demais
e por acaso caiu num trecho fácil. Por isso a medição foi repetida com 64: o
serviço acertou 58, ou **90,6 %**, contra 89,58 % do `evaluate.py` sobre as
10.000 imagens de teste. Um ponto de diferença em 64 amostras é ruído amostral,
não divergência de pipeline.

E os dois endpoints não divergem em **nenhuma** das 64 imagens: mesma predição,
mesmos 6 erros, e a confiança bate dígito a dígito (diferença máxima 0,0000).
Era o esperado, e é justamente o que se quer confirmar: `/prever_lote` não é um
caminho de código paralelo com pré-processamento próprio — é o mesmo
`preprocessar()` de sempre, seguido de um `torch.cat`. Uma única divergência
apontaria bug no empilhamento do lote (imagem trocada de posição, tensor
concatenado na dimensão errada), e é um bug que passa despercebido se você só
olhar a acurácia agregada dos dois.

### Registro de baixa confiança

Das 64 imagens, **4 caíram abaixo do limite de 0,5** e foram para
`outputs/predicoes_baixa_confianca.jsonl`:

```
amostra_026.png  Camisa   48.6%  [Camisa 49% / Casaco 48% / Pulôver 3%]
amostra_048.png  Pulôver  44.4%  [Pulôver 44% / Casaco 29% / Camisa 25%]
amostra_049.png  Camisa   48.9%  [Camisa 49% / Pulôver 44% / Casaco 5%]
amostra_051.png  Casaco   43.8%  [Casaco 44% / Camisa 30% / Pulôver 26%]
```

As quatro caem no **mesmo bloco confuso que a matriz de confusão mostra no
conjunto de teste**: camisa, casaco e pulôver. Sem rótulo nenhum, só pela
confiança, o serviço isolou em produção exatamente a região que o modelo não
domina — e são essas as candidatas naturais a rotulagem manual.

Cada uma aparece **duas vezes** no arquivo, uma por `/prever` e outra por
`/prever_lote`: é a evidência de que a regra vive em `montar_resultado()` e vale
para os dois endpoints, não só para o primeiro que foi escrito. O arquivo é
*append-only*, então o número de linhas cresce a cada execução do teste de
integração (48 linhas hoje, das mesmas 4 amostras) — o que interessa não é a
contagem bruta, e sim **quais** amostras reaparecem sempre.

### O que o limiar de confiança NÃO pega

Vale medir o mecanismo antes de confiar nele. Das 64 imagens, o serviço errou 6.
O limiar sinalizou 4. A interseção é **uma só** (`amostra_049`):

| | Sinalizadas (4) | Não sinalizadas (60) |
|---|---|---|
| **Erradas (6)** | 1 | 5 |
| **Certas (58)** | 3 | 55 |

Ou seja: o limiar encontrou **1 dos 6 erros**, e 3 dos 4 alertas eram predições
corretas. Como detector de erro ele é fraco — 17 % de revocação. Como detector
de *região difícil* ele é excelente, e é para isso que serve: alimentar o
retreino com o que confunde o modelo, não auditar respostas uma a uma.

O erro mais instrutivo é `amostra_023`: uma **bota** classificada como
**sandália com 99,5 % de confiança**. Nenhum limiar razoável pega isso. Confiança
alta não é sinônimo de acerto — é só a forma do softmax depois do treino.

### Comportamento fora do domínio (limitação encontrada)

Enviando **ruído aleatório** de 28×28, o modelo respondeu `Bolsa` com **84 % de
confiança** — acima do limite, portanto **não registrado**. Isso expõe uma
limitação real do mecanismo: redes com softmax são notoriamente
*superconfiantes* fora da distribuição de treino, e um limiar de confiança não
detecta entrada absurda. Para isso seriam necessárias técnicas de detecção de
out-of-distribution (energia, ODIN, ensembles), fora do escopo desta entrega.

### Contêiner Docker

| Item | Resultado |
|---|---|
| Build | OK — `docker build -t cnn-roupas -f deploy/Dockerfile .` |
| Tamanho da imagem | **1,34 GB** |
| Startup | modelo carregado + aquecido em 248,5 ms |
| `HEALTHCHECK` | `healthy` após ~25 s (respeitando `start-period`) |
| Teste de integração contra o contêiner | 20/20 corretos, paridade preservada |
| Volume | pelo volume montado, o contêiner leu os registros que o host já havia gravado (16 linhas naquele momento) |

Três coisas encontradas ao containerizar, que valem registro:

1. **A imagem tem 1,34 GB, não "~300 MB"** como o comentário original do
   Dockerfile estimava. O `--index-url .../whl/cpu` de fato evita as bibliotecas
   CUDA, mas o próprio torch descompactado em Linux passa de 1 GB. A estimativa
   otimista não sobreviveu à medição — e o comentário do Dockerfile foi
   corrigido para o valor medido, em vez de deixar no código um número que a
   primeira pessoa a rodar `docker images` desmente.

2. **`PYTHONUNBUFFERED=1` foi necessário.** Sem ele, o stdout do Python dentro
   do contêiner é buffer de bloco (não é um TTY) e as linhas de startup só
   apareciam muito depois — `docker logs` ficava vazio justamente quando é a
   única janela para dentro do processo. Descoberto na prática: o primeiro
   contêiner subiu sem mostrar log nenhum.

3. **Aviso de NumPy ausente.** O torch emite
   `UserWarning: Failed to initialize NumPy` no startup, porque a imagem não
   instala numpy. É inofensivo aqui — o serviço não usa a ponte
   tensor↔numpy — e instalar a dependência só para calar o aviso
   contrariaria o princípio de imagem mínima que o próprio Dockerfile declara.
   Fica documentado em vez de mascarado.

### Caminhos de erro verificados

| Cenário | Resposta |
|---|---|
| Arquivo corrompido no meio do lote | 2 processados, 1 falha — sucesso parcial |
| Lote de 65 imagens (limite 64) | HTTP 413 com mensagem orientando dividir |
| Arquivo não-imagem | HTTP 400 |
| Arquivo vazio | HTTP 400 |

---

## Conclusão

O que este trabalho entrega não é "uma CNN que acerta 89,58 %". É o caminho
inteiro — dado, treino, diagnóstico, exportação, serviço, contêiner — com as
medições que sustentam cada decisão, inclusive as que contrariaram a expectativa.

**Três medições mudaram o que eu achava que sabia:**

1. **Batching não acelerou a inferência.** Com 64 imagens, o ganho por imagem
   foi 0,9× — nenhum. O endpoint de lote continua valendo, mas por eliminar 63
   viagens de rede (5,3× no host, 7,2× pelo contêiner), não por ajudar o modelo.
   O gargalo é o transporte: ~6 ms de HTTP contra menos de 1 ms de rede neural.
2. **O pré-processamento não domina.** A intuição comum diz que em modelos
   pequenos o custo está em decodificar e normalizar a imagem. Medido: 0,319 ms
   de pré-processamento contra 0,638 ms de inferência — a rede custa o dobro.
3. **O limiar de confiança quase não pega erro.** Ele sinalizou 4 imagens em 64
   e só 1 delas estava errada; dos 6 erros, escapou 5. Os erros de maior
   confiança do conjunto de teste estão todos entre 99 % e 100 %.

**O que funcionou como esperado:** a paridade de pré-processamento entre treino
e serviço (90,6 % na API contra 89,58 % no `evaluate.py`), a equivalência exata
entre os dois endpoints (mesmas 64 predições, mesmas confianças), o registro de
baixa confiança isolando sozinho o bloco camisa/casaco/pulôver que a matriz de
confusão já apontava, e o contêiner reproduzindo tudo isso com o volume montado.

**As limitações, sem maquiagem:**

| Limitação | Consequência |
|---|---|
| Modelo levemente subajustado (melhor época = última) | Havia acurácia disponível em treinar mais |
| Camisa com revocação 0,594 | 28×28 em tons de cinza não carrega gola nem botão |
| Métricas em memória do processo | Reiniciar zera; com réplicas, cada uma tem as suas |
| Limiar de confiança não detecta *out-of-distribution* | Ruído aleatório virou `Bolsa` com 84 % |
| Imagem Docker de 1,34 GB | Aceitável para a disciplina, cara para produção real |

**O que eu faria a seguir, nesta ordem:** (1) treinar até o early stopping
realmente disparar, já que ele nunca disparou; (2) subir a resolução para 64×64
e ver quanto da revocação da Camisa volta; (3) trocar o registro em memória por
um exportador Prometheus; (4) usar as amostras de baixa confiança acumuladas
como conjunto de rotulagem manual e fechar o ciclo de retreino que o README
desenha no diagrama da Etapa 1.

O ciclo do diagrama, aliás, é o ponto: o serviço não é o fim do pipeline. Ele é
o que produz os dados do próximo treino — e o arquivo
`predicoes_baixa_confianca.jsonl` é a única peça deste projeto que existe
justamente para isso.

---

### Nota sobre os arquivos deste relatório

As figuras acima estão em `figuras/`, versionadas junto com o texto. Elas são
cópias das que o `train.py` e o `evaluate.py` geram em `outputs/` — pasta que o
`.gitignore` exclui de propósito, porque tudo ali é reproduzível a partir do
código e da semente fixa. Um relatório cujas imagens só existem na máquina de
quem rodou o treino, porém, não é um relatório: por isso as três que sustentam a
análise foram promovidas a arquivo versionado.
