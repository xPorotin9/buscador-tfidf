"""Descarga y procesa los dos corpus del buscador.

- Reuters-21578 (vía NLTK): 10 788 noticias con sus categorías.
- Cranfield (GitHub oussbenk/cranfield-trec-dataset): 1400 resúmenes,
  225 consultas y relevancias marcadas por expertos.

Todo queda en data/processed/ como archivos .jsonl (una línea = un registro).
Uso:  python scripts/descargar_datos.py
"""
import json
import re
import sys
import urllib.request
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
DIR_RAW = RAIZ / "data" / "raw"
DIR_PROC = RAIZ / "data" / "processed"
DIR_NLTK = RAIZ / "data" / "nltk_data"

URL_CRANFIELD = "https://raw.githubusercontent.com/oussbenk/cranfield-trec-dataset/main"
ARCHIVOS_CRANFIELD = ["cran.all.1400.xml", "cran.qry.xml", "cranqrel.trec.txt"]


def guardar_jsonl(registros, ruta):
    with open(ruta, "w", encoding="utf-8") as f:
        for r in registros:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"  {ruta.relative_to(RAIZ)}: {len(registros)} registros")


# ---------------------------------------------------------------------------
# Reuters-21578: el título es la primera línea de cada noticia y el resto es
# el cuerpo. Las categorías (coffee, gold, crude...) sirven como relevancia.
# ---------------------------------------------------------------------------
def procesar_reuters():
    import nltk

    DIR_NLTK.mkdir(parents=True, exist_ok=True)
    nltk.data.path.insert(0, str(DIR_NLTK))
    nltk.download("reuters", download_dir=str(DIR_NLTK), quiet=True)

    # El lector de NLTK necesita el corpus descomprimido
    zip_reuters = DIR_NLTK / "corpora" / "reuters.zip"
    if zip_reuters.exists() and not (DIR_NLTK / "corpora" / "reuters").exists():
        import zipfile
        with zipfile.ZipFile(zip_reuters) as z:
            z.extractall(DIR_NLTK / "corpora")

    from nltk.corpus import reuters

    registros = []
    for fid in reuters.fileids():
        crudo = reuters.raw(fid).strip()
        lineas = crudo.split("\n", 1)
        titulo = " ".join(lineas[0].split())
        cuerpo = " ".join(lineas[1].split()) if len(lineas) > 1 else ""
        registros.append({
            "doc_id": fid,
            "titulo": titulo,
            "texto": cuerpo,
            "categorias": reuters.categories(fid),
        })
    guardar_jsonl(registros, DIR_PROC / "reuters_docs.jsonl")


# ---------------------------------------------------------------------------
# Cranfield: mismo parser que en el notebook de la Evidencia 3.
# Las consultas se numeran 1..225 en orden de aparición, igual que en qrels.
# ---------------------------------------------------------------------------
def leer_campo(bloque, etiqueta):
    m = re.search(f"<{etiqueta}>(.*?)</{etiqueta}>", bloque, re.S)
    return " ".join(m.group(1).split()) if m else ""


def procesar_cranfield():
    DIR_RAW.mkdir(parents=True, exist_ok=True)
    for nombre in ARCHIVOS_CRANFIELD:
        destino = DIR_RAW / nombre
        if not destino.exists():
            urllib.request.urlretrieve(f"{URL_CRANFIELD}/{nombre}", destino)

    raw_docs = (DIR_RAW / "cran.all.1400.xml").read_text(encoding="utf-8")
    docs = [{
        "doc_id": leer_campo(b, "docno"),
        "titulo": leer_campo(b, "title"),
        "texto": leer_campo(b, "text"),
        "categorias": [],
    } for b in re.findall(r"<doc>(.*?)</doc>", raw_docs, re.S)]
    guardar_jsonl(docs, DIR_PROC / "cranfield_docs.jsonl")

    raw_q = (DIR_RAW / "cran.qry.xml").read_text(encoding="utf-8")
    textos = [" ".join(t.split()) for t in re.findall(r"<title>(.*?)</title>", raw_q, re.S)]

    relevantes = {}
    for linea in (DIR_RAW / "cranqrel.trec.txt").read_text(encoding="utf-8").splitlines():
        partes = linea.split()
        if len(partes) == 4 and int(partes[3]) > 0:
            relevantes.setdefault(int(partes[0]), []).append(partes[2])

    consultas = [{
        "query_id": i,
        "consulta": t,
        "relevantes": relevantes.get(i, []),
    } for i, t in enumerate(textos, start=1)]
    guardar_jsonl(consultas, DIR_PROC / "cranfield_consultas.jsonl")


if __name__ == "__main__":
    DIR_PROC.mkdir(parents=True, exist_ok=True)
    print("Reuters-21578 ...")
    procesar_reuters()
    print("Cranfield ...")
    procesar_cranfield()
    print("Listo.")
    sys.exit(0)
