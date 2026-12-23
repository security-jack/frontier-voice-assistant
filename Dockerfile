FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN groupadd --gid 1000 havoice \
    && useradd --uid 1000 --gid havoice --create-home havoice
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src/ ./src/
RUN pip install --no-cache-dir .

USER havoice
ENTRYPOINT ["ha-voice"]
CMD ["--hub"]
