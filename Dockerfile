# Imagen para Hugging Face Spaces (SDK Docker, puerto 7860)
FROM python:3.11-slim

RUN useradd -m -u 1000 user
USER user
ENV PATH="/home/user/.local/bin:$PATH" \
    PYTHONUNBUFFERED=1
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

COPY --chown=user . .

# Datos e índices se preparan al construir la imagen: la app arranca en segundos
RUN python scripts/descargar_datos.py && python -m buscador.indice

EXPOSE 7860
CMD ["uvicorn", "buscador.api:app", "--host", "0.0.0.0", "--port", "7860"]
