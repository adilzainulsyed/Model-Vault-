FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cpu \
    torch torchvision \
    && pip install --no-cache-dir -r requirements.txt \
    && groupadd --system modelvault \
    && useradd --system --gid modelvault --create-home modelvault \
    && mkdir -p checkpoints unlearning_runs experiments data \
    && chown -R modelvault:modelvault /app

COPY --chown=modelvault:modelvault api/ ./api/
COPY --chown=modelvault:modelvault src/ ./src/

USER modelvault

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
