"""API con FastAPI y la página web.

GET /api/buscar?q=...&k=10&metodo=bm25&corpus=reuters
GET /api/comparar?q=...&k=10&a=ingenuo&b=bm25&corpus=reuters
GET /api/metricas
GET /api/salud
GET /api/corpus

Arranque:  uvicorn buscador.api:app --port 7860
"""
import json
import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .datos import CORPUS, RAIZ
from .indice import Motor
from .metodos import METODOS

DIR_WEB = RAIZ / "web"
RUTA_METRICAS = RAIZ / "resultados" / "metricas.json"

EJEMPLOS = {
    "reuters": ["the price of coffee in Colombia", "OPEC crude oil production quotas",
                "gold mining output", "Soviet Union purchases of US wheat",
                "central bank raises interest rates"],
    "cranfield": ["supersonic flow over a wing", "heat transfer in boundary layer",
                  "buckling of cylindrical shells", "shock wave interaction with a flat plate"],
}

motor = Motor()


@asynccontextmanager
async def ciclo_de_vida(app):
    # Los índices se construyen (o se cargan de disco) una sola vez al arrancar
    if os.environ.get("BUSCADOR_PRECALENTAR", "1") == "1":
        motor.precalentar()
    yield


app = FastAPI(title="Buscador de documentos con TF-IDF", lifespan=ciclo_de_vida)


def _buscar(q, k, metodo, corpus):
    try:
        indice = motor.obtener(corpus, metodo)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    t0 = time.perf_counter()
    resultados = indice.buscar(q, k)
    return {
        "consulta": q,
        "metodo": metodo,
        "corpus": corpus,
        "k": k,
        "tiempo_ms": round((time.perf_counter() - t0) * 1000, 1),
        "resultados": resultados,
    }


@app.get("/api/buscar")
def buscar(q: str = Query("", max_length=500), k: int = Query(10, ge=1, le=50),
           metodo: str = "bm25", corpus: str = "reuters"):
    return _buscar(q, k, metodo, corpus)


@app.get("/api/comparar")
def comparar(q: str = Query("", max_length=500), k: int = Query(10, ge=1, le=50),
             a: str = "ingenuo", b: str = "bm25", corpus: str = "reuters"):
    return {"a": _buscar(q, k, a, corpus), "b": _buscar(q, k, b, corpus)}


@app.get("/api/metricas")
def metricas():
    if not RUTA_METRICAS.exists():
        raise HTTPException(status_code=404, detail="Ejecuta scripts/evaluar.py para generar las métricas")
    datos = json.loads(RUTA_METRICAS.read_text(encoding="utf-8"))
    datos.pop("detalle_por_consulta", None)
    return datos


@app.get("/api/salud")
def salud():
    info = {}
    for c in CORPUS:
        indices = {m: motor.obtener(c, m) for m in METODOS}
        info[c] = {
            "nombre": CORPUS[c]["nombre"],
            "documentos": len(next(iter(indices.values())).docs),
            "vocabulario": {m: i.vocabulario for m, i in indices.items()},
        }
    return {"estado": "ok", "corpus": info}


@app.get("/api/corpus")
def corpus():
    return {
        "corpus": {c: {**v, "ejemplos": EJEMPLOS[c]} for c, v in CORPUS.items()},
        "metodos": {n: m.descripcion for n, m in METODOS.items()},
    }


@app.get("/")
def inicio():
    return FileResponse(DIR_WEB / "index.html")


app.mount("/static", StaticFiles(directory=DIR_WEB), name="static")
