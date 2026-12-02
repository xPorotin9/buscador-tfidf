"""Construcción y caché de los índices (un índice por corpus y método).

Construir el índice de Reuters con bigramas tarda unos segundos, así que se
guarda en data/indice/ con pickle y las siguientes veces solo se carga.
Uso para precalcular todo:  python -m buscador.indice
"""
import pickle
import threading
import time

from .datos import CORPUS, RAIZ, cargar_docs
from .metodos import METODOS, construir, textos_normalizados

DIR_INDICE = RAIZ / "data" / "indice"
VERSION = 2  # subir si cambia la forma de indexar, para invalidar la caché


class Motor:
    def __init__(self):
        self._indices = {}
        self._corpus = {}  # corpus -> (docs, textos normalizados), compartidos por los 4 métodos
        self._lock = threading.Lock()

    def _documentos(self, corpus):
        if corpus not in self._corpus:
            docs = cargar_docs(corpus)
            self._corpus[corpus] = (docs, textos_normalizados(docs))
        return self._corpus[corpus]

    def obtener(self, corpus: str, metodo: str):
        if corpus not in CORPUS:
            raise ValueError(f"Corpus desconocido: {corpus}. Opciones: {list(CORPUS)}")
        if metodo not in METODOS:
            raise ValueError(f"Método desconocido: {metodo}. Opciones: {list(METODOS)}")
        clave = (corpus, metodo)
        with self._lock:
            if clave not in self._indices:
                self._indices[clave] = _cargar_o_construir(corpus, metodo, *self._documentos(corpus))
            return self._indices[clave]

    def precalentar(self):
        for corpus in CORPUS:
            for metodo in METODOS:
                self.obtener(corpus, metodo)


def _cargar_o_construir(corpus, metodo, docs, normalizados):
    ruta = DIR_INDICE / f"v{VERSION}_{corpus}_{metodo}.pkl"
    if ruta.exists():
        with open(ruta, "rb") as f:
            indice = pickle.load(f)
        indice.adjuntar(docs, normalizados)
        return indice
    indice = construir(metodo, docs, normalizados=normalizados)
    DIR_INDICE.mkdir(parents=True, exist_ok=True)
    with open(ruta, "wb") as f:
        pickle.dump(indice, f, protocol=pickle.HIGHEST_PROTOCOL)
    return indice


if __name__ == "__main__":
    motor = Motor()
    for c in CORPUS:
        for m in METODOS:
            t0 = time.time()
            idx = motor.obtener(c, m)
            print(f"{c:<10} {m:<13} vocabulario={idx.vocabulario:>7}  {time.time() - t0:.1f}s")
