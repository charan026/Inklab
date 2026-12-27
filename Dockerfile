FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN --mount=type=secret,id=ca_bundle,target=/etc/ssl/certs/ca-certificates.crt pip install --no-cache-dir --only-binary=:all: -r requirements.txt && pip check
COPY --chown=10001:10001 inklab ./inklab
COPY --chown=10001:10001 web ./web
COPY --chown=10001:10001 artifacts ./artifacts
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "from urllib.request import urlopen; urlopen('http://localhost:8000/api/report',timeout=3)"
CMD ["python","-m","uvicorn","inklab.api:app","--host","0.0.0.0","--port","8000"]
