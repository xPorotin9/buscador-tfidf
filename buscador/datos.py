"""Carga de los corpus ya procesados por scripts/descargar_datos.py."""
import json
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
DIR_PROC = RAIZ / "data" / "processed"

CORPUS = {
    "reuters": {
        "nombre": "Reuters-21578",
        "descripcion": "Noticias económicas de la agencia Reuters (1987), en inglés.",
        "docs": "reuters_docs.jsonl",
    },
    "cranfield": {
        "nombre": "Cranfield",
        "descripcion": "Resúmenes de artículos de aerodinámica (años 60), en inglés.",
        "docs": "cranfield_docs.jsonl",
    },
}


def leer_jsonl(ruta: Path) -> list[dict]:
    with open(ruta, encoding="utf-8") as f:
        return [json.loads(linea) for linea in f if linea.strip()]


def cargar_docs(corpus: str) -> list[dict]:
    """Lista de documentos con doc_id, titulo, texto y categorias."""
    ruta = DIR_PROC / CORPUS[corpus]["docs"]
    if not ruta.exists():
        raise FileNotFoundError(
            f"No existe {ruta}. Ejecuta primero: python scripts/descargar_datos.py"
        )
    return leer_jsonl(ruta)


def cargar_consultas(corpus: str) -> list[dict]:
    """Consultas de evaluación con su lista de documentos relevantes.

    Cranfield trae relevancias hechas por expertos. En Reuters un documento es
    relevante si tiene la categoría objetivo de la consulta.
    """
    if corpus == "cranfield":
        consultas = leer_jsonl(DIR_PROC / "cranfield_consultas.jsonl")
        return [c for c in consultas if c["relevantes"]]

    definiciones = json.loads((RAIZ / "data" / "consultas_reuters.json").read_text(encoding="utf-8"))
    docs = cargar_docs("reuters")
    consultas = []
    for i, d in enumerate(definiciones, start=1):
        rel = [doc["doc_id"] for doc in docs if d["categoria"] in doc["categorias"]]
        consultas.append({"query_id": i, "consulta": d["consulta"],
                          "categoria": d["categoria"], "relevantes": rel})
    return consultas
