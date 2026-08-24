# Dockerfile — empacota o SERVIÇO (não o treino) em um contêiner.
#
# Construir e rodar, a partir da pasta cnn/:
#   docker build -t cnn-roupas -f deploy/Dockerfile .
#   docker run -p 8000:8000 cnn-roupas
#
# Observe o que entra na imagem: apenas o código do serviço e os artefatos
# (modelo + classes). Dataset, notebooks e scripts de treino ficam de fora —
# imagem de produção deve ser mínima.

FROM python:3.12-slim

WORKDIR /app

# Sem isto, o stdout do Python fica em buffer de bloco (dentro do contêiner ele
# não é um TTY) e os logs só aparecem quando o buffer enche — às vezes muito
# depois do evento, às vezes nunca, se o processo morrer antes. `docker logs`
# fica inútil justamente na hora em que você mais precisa dele.
ENV PYTHONUNBUFFERED=1

# torch em versão CPU: sem o --index-url abaixo, o pip traz as bibliotecas CUDA
# e a imagem passa de 2,5 GB. Medido nesta entrega: 1,34 GB. (O comentário
# original desta linha estimava ~300 MB — o torch descompactado em Linux, por
# si só, já passa de 1 GB. Estimativa corrigida pela medição.)
RUN pip install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cpu torch==2.5.1 \
 && pip install --no-cache-dir \
    fastapi==0.115.* "uvicorn[standard]==0.32.*" python-multipart pillow

COPY deploy/api.py               /app/deploy/api.py
COPY deploy/metricas.py          /app/deploy/metricas.py
COPY deploy/registro.py          /app/deploy/registro.py
COPY outputs/modelo_scriptado.pt /app/outputs/modelo_scriptado.pt
COPY outputs/classes.json        /app/outputs/classes.json

# O registro de baixa confiança é escrito aqui dentro. O sistema de arquivos do
# contêiner é EFÊMERO: sem um volume, esse histórico some no próximo `docker run`
# — e ele é justamente o insumo do retreino. Em produção, monte um volume:
#   docker run -p 8000:8000 -v "%cd%/outputs:/app/outputs" cnn-roupas
VOLUME ["/app/outputs"]

EXPOSE 8000

# Health check: o Docker reinicia o contêiner se o endpoint parar de responder
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/saude')"

CMD ["python", "-m", "uvicorn", "deploy.api:app", "--host", "0.0.0.0", "--port", "8000"]
