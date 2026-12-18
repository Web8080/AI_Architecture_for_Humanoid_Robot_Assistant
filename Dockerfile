# Lightweight CPU image: safety gate, HAL mocks, trained baseline
# models, health check and light tests. Not a hardware deployment
# image. Author: Victor Ibhafidon
FROM python:3.12-slim

WORKDIR /app

COPY requirements-light.txt .
RUN pip install --no-cache-dir -r requirements-light.txt

COPY src ./src
COPY training ./training
COPY models ./models
COPY scripts ./scripts
COPY configs ./configs
COPY tests ./tests
COPY evaluation ./evaluation

RUN useradd --create-home robot && chown -R robot:robot /app
USER robot

HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD python scripts/health_check.py || exit 1

CMD ["python", "scripts/health_check.py"]
