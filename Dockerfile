FROM python:3.10-slim

WORKDIR /app

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN pip install --only-binary=all --prefer-binary \
    numpy pandas scipy joblib threadpoolctl

RUN pip install --only-binary=all --prefer-binary \
    scikit-learn

RUN pip install --only-binary=all --prefer-binary \
    xgboost flask flask-cors

RUN pip install --only-binary=all --prefer-binary \
    matplotlib seaborn

COPY generate_data.py train.py app.py ./

RUN python generate_data.py

RUN OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python train.py

ENV PORT=5001 \
    MODEL_DIR=/app/models \
    FLASK_APP=app.py \
    FLASK_ENV=production

EXPOSE 5001

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:5001/health || exit 1

CMD ["python", "app.py"]
