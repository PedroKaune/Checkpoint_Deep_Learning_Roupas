# Roteiro da demonstração — 5 minutos

> Caminho C — serviço completo. Abrir antes: `CAMINHO_C.md`, a página
> `http://127.0.0.1:8000` e um terminal. Contêiner **já rodando** antes de
> começar a falar (o `docker run` leva ~25 s até ficar `healthy`).

## Preparação (fazer ANTES, com a sala ainda entrando)

```powershell
docker run -d --name cnn-roupas -p 8000:8000 -v "${PWD}\outputs:/app/outputs" cnn-roupas
docker inspect --format '{{.State.Health.Status}}' cnn-roupas   # esperar "healthy"
```

Deixe abertos: navegador em `127.0.0.1:8000`, `figuras/matriz_confusao.png`,
`figuras/erros_teste.png` e um terminal na pasta `cnn/`.

---

## 0:00–0:30 — A tese

> "Escolhi o Caminho C. A ideia central: **o modelo é a parte fácil**. Ele treina
> em 12 minutos e acerta 89,58 %. O que quebra é o serviço — e quase tudo que eu
> supunha sobre desempenho estava errado até eu medir."

## 0:30–1:30 — O modelo, em três gráficos

**Curvas** — "A validação vai melhor que o treino nas 12 épocas. Não é vazamento:
o treino é medido com augmentation (flip, crop, rotação) e com dropout ligado; a
validação vê a imagem limpa e a rede inteira. Isso é o oposto de overfitting — e
o early stopping nunca disparou, a melhor época foi a última. O modelo está
levemente **subajustado**: parei por tempo, não por convergência."

**Matriz de confusão** — "O erro não está espalhado. Calçados: 94 a 98 %. Calça e
bolsa: 98 %. Todo o prejuízo está na parte de cima, e o buraco é a **camisa:
revocação 0,594**. Das 1.000 camisas, 406 viraram outra coisa — 353 delas foram
para camiseta, casaco ou pulôver. Em 28×28 e em cinza, gola e botão não
sobrevivem à resolução. Não é falta de rede, é falta de informação na entrada."

**Erros com maior confiança** — "Os 12 piores erros do teste estão todos entre 99
e 100 % de confiança. Guardem isso: vai voltar no fim."

## 1:30–3:00 — O serviço, ao vivo

1. **Uma imagem** — arrastar na página, mostrar top-3 e os dois tempos.
   > "Devolvo top-3, não só a classe. E devolvo `tempo_inferencia_ms` separado de
   > `tempo_total_ms` — separação que vai justificar a próxima parte."

2. **Lote** — selecionar ~20 imagens de `outputs/amostras_api/`.
   > "Uma requisição, uma passada pelo modelo. Se uma imagem estiver corrompida,
   > as outras continuam: ela volta com `ok: false` e o motivo. Derrubar 64
   > imagens por causa de uma é o comportamento errado para processamento em massa."

3. **/metricas** — clicar em atualizar.
   > "Contagem por endpoint, erros, e duas latências: handler completo e só o
   > forward do modelo. O contador é protegido por Lock — `contador += 1` não é
   > atômico em Python e o uvicorn atende concorrente."

## 3:00–4:00 — As três coisas que a medição desmentiu

> 1. **"Lote acelera a inferência."** Falso aqui. Com 64 imagens o ganho por
>    imagem foi 0,9× — nenhum. Em CPU, com 98 mil parâmetros, o gargalo já é a
>    aritmética da convolução e o PyTorch já usa os núcleos. Em GPU seria o
>    contrário.
> 2. **Então por que o endpoint existe?** Porque ponta a ponta ele é **5,3× mais
>    rápido no host e 7,2× pelo contêiner** — eliminando 63 viagens de rede, 63
>    handshakes, 63 parsings de multipart. O gargalo é o transporte: 6 ms de HTTP
>    contra menos de 1 ms de rede neural. Otimizar o modelo aqui seria otimizar a
>    parte errada.
> 3. **"Pré-processamento domina em modelo pequeno."** Falso: 0,319 ms de
>    pré-processamento contra 0,638 ms de inferência. A rede custa o dobro.

## 4:00–4:30 — O registro de baixa confiança e o ciclo

```powershell
Get-Content outputs\predicoes_baixa_confianca.jsonl -Tail 3
```

> "Toda predição abaixo de 0,5 vai para este arquivo, em JSON Lines. A regra vive
> em um ponto único, `montar_resultado()`, por onde passam os dois endpoints. Em
> 64 imagens ele sinalizou 4 — e as 4 caíram exatamente no bloco
> camisa/casaco/pulôver que a matriz de confusão já apontava. Sem nenhum rótulo,
> só pela confiança, o serviço em produção reencontrou sozinho a fraqueza do
> modelo. É esse arquivo que alimenta o próximo retreino."

**A parte honesta** (não pule):
> "Mas medi o mecanismo: dos 6 erros, ele pegou 1. Três dos quatro alertas eram
> predições corretas. Lembram dos erros com 99 % de confiança? É por isso. Como
> detector de erro o limiar é fraco; como detector de *região difícil* é ótimo —
> e é para isso que serve."

## 4:30–5:00 — Limites e próximo passo

> "Limites que assumo: métricas vivem na memória do processo — reiniciou, zerou;
> em produção vira Prometheus. O limiar não detecta *out-of-distribution*: mandei
> ruído aleatório e o modelo respondeu **Bolsa com 84 %**, acima do limite,
> portanto nem registrado. E a imagem Docker tem 1,34 GB, não os ~300 MB que eu
> tinha estimado no comentário — o torch sozinho passa de 1 GB.
>
> Próximo passo, em ordem: treinar até o early stopping realmente disparar; subir
> para 64×64 e ver quanto da camisa volta; trocar as métricas por Prometheus; e
> usar as amostras de baixa confiança como conjunto de rotulagem. O serviço não é
> o fim do pipeline — é o que produz os dados do próximo treino."

---

## Perguntas prováveis — respostas de bolso

| Pergunta | Resposta curta |
|---|---|
| Como garante que o servidor pré-processa igual ao treino? | 64 imagens pela API: 90,6 % contra 89,58 % do `evaluate.py`. E os dois endpoints deram predição idêntica nas 64, com diferença de confiança 0,0000. |
| Por que 20 imagens não bastavam? | Deu 20/20 = 100 %, número bonito e sem valor: amostra pequena demais. Por isso repeti com 64. |
| Por que não usa `src/` na API? | Separação pesquisa/produção. O serviço depende só de `modelo_scriptado.pt` e `classes.json`. |
| Por que TorchScript? | Não depende da classe Python do modelo; carrega em qualquer processo com torch. |
| Por que aquecer o modelo no startup? | A primeira inferência levou ~115 ms contra ~0,7 ms nas seguintes. Sem aquecer, o primeiro usuário paga o *cold start* — e o health check responderia "ok" antes de estar pronto. |
| Por que JSON Lines e não CSV ou banco? | Append barato, cada linha independente sobrevive a processo morto no meio da escrita, e `pandas.read_json(lines=True)` lê tudo. Banco seria a escolha certa em produção real. |
| E se falhar ao escrever o log? | A predição continua e volta ao cliente. O erro vai para `logging.warning` e `registrar()` devolve `False` — não é engolido em silêncio. Tem teste cobrindo. |
| Por que limite de 64 e 5 MB? | Sem limite, um cliente com laço errado derruba o serviço. Valido antes de decodificar, para não gastar CPU com o que vai ser rejeitado. |
| Testou concorrência? | Teste com 8 threads × 200 incrementos verificando que nenhuma contagem se perde. |
| Por que `PYTHONUNBUFFERED=1`? | Sem isso o stdout dentro do contêiner fica em buffer de bloco e o `docker logs` fica vazio. Descobri na prática: o primeiro contêiner subiu sem log nenhum. |
| Quantos testes? | 17 unitários (`pytest deploy/test_deploy.py`, ~0,2 s) mais o teste de integração contra o servidor. |

## Se algo der errado ao vivo

- Contêiner não sobe → `docker logs cnn-roupas`; se faltar modelo, rode local com
  `python -m uvicorn deploy.api:app --port 8000`.
- Página não responde → `curl http://127.0.0.1:8000/saude`.
- Sem tempo → corte a seção 4:00–4:30 e vá direto para limites; **não corte** a
  parte 3:00–4:00, que é o núcleo do trabalho.
