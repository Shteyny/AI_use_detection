FROM python:3.10-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends fonts-dejavu-core libgomp1 && rm -rf /var/lib/apt/lists/*
COPY backend/requirements.txt backend/
COPY pyproject.toml .
COPY src src
RUN pip install --no-cache-dir torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir '.[video,ml,advanced]' -r backend/requirements.txt
COPY ml_engine ml_engine
COPY backend/app backend/app
COPY demo/config.json demo/config.json
USER 10001
CMD ["uvicorn","backend.app.main:app","--host","0.0.0.0","--port","8000","--ws-max-size","16777216"]
