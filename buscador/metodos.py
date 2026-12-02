"""Los cuatro métodos de búsqueda, con la misma interfaz buscar(consulta, k).

1. ingenuo       Σ f(w,d): solo frecuencia (Tabla 1 de Ramos, 2003).
2. tfidf_ramos   Σ f(w,d) × log(|D| / f(w,D)): la fórmula exacta del paper.
3. tfidf_coseno  TF-IDF con minúsculas, stopwords, stemming, bigramas y
                 sublinear_tf, comparado con similitud coseno.
4. bm25          Okapi BM25 (k1 = 1.5, b = 0.75) sobre los mismos tokens.

Los dos primeros replican el paper tal cual: no pasan a minúsculas ni quitan
stopwords, que es justamente el ruido que Ramos deja a propósito.
"""
import math
import re

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from . import preprocesamiento as pp

POOL_FRASE = 200        # candidatos donde se busca la frase exacta
PALABRAS_FRAGMENTO = 40  # largo del extracto que se muestra


# ---------------------------------------------------------------------------
# Clase base: guarda los documentos, aplica el bonus por frase exacta,
# arma el fragmento y devuelve los resultados con el formato común.
# ---------------------------------------------------------------------------
class Metodo:
    nombre = ""
    descripcion = ""
    minusculas = True

    def __init__(self, docs: list[dict], bono_frase: float = 0.1, normalizados: list[str] | None = None):
        self.bono_frase = bono_frase
        self.ids = [d["doc_id"] for d in docs]
        self.textos = [f"{d['titulo']} {d['texto']}" for d in docs]
        self._indexar()
        del self.textos  # solo se necesitan para construir el índice
        self.adjuntar(docs, normalizados)

    # Los documentos y sus textos normalizados se comparten entre los cuatro
    # métodos de un corpus, así hay una sola copia en memoria y no se guardan
    # dentro de cada índice en disco.
    def adjuntar(self, docs: list[dict], normalizados: list[str] | None = None):
        self.docs = docs
        self.normalizados = normalizados if normalizados is not None else textos_normalizados(docs)

    def __getstate__(self):
        estado = self.__dict__.copy()
        estado.pop("docs", None)
        estado.pop("normalizados", None)
        return estado

    # Cada subclase implementa estas tres piezas
    def _indexar(self):
        raise NotImplementedError

    def _puntajes_base(self, consulta: str) -> np.ndarray:
        raise NotImplementedError

    def _aportes(self, consulta: str, i: int) -> dict[str, float]:
        """Cuánto aportó cada término de la consulta al puntaje del doc i."""
        raise NotImplementedError

    def _terminos_resaltar(self, consulta: str) -> set[str]:
        """Formas (ya transformadas) que se resaltan en el fragmento."""
        raise NotImplementedError

    def _forma(self, palabra: str) -> str:
        """Transforma una palabra del documento igual que se indexó."""
        return pp.raiz(palabra.lower())

    # -- frase exacta -------------------------------------------------------
    def _frase(self, consulta: str) -> str | None:
        frase = pp.normalizar(consulta)
        return f" {frase} " if len(frase.split()) >= 2 else None

    def puntajes(self, consulta: str) -> tuple[np.ndarray, np.ndarray]:
        """Puntaje de cada documento (con bonus) y máscara de frase exacta."""
        base = self._puntajes_base(consulta).astype(float)
        exacta = np.zeros(len(self.docs), dtype=bool)
        frase = self._frase(consulta)
        if frase and base.max() > 0:
            n = min(POOL_FRASE, len(base))
            candidatos = np.argpartition(-base, n - 1)[:n]
            for i in candidatos:
                if base[i] > 0 and frase in self.normalizados[i]:
                    exacta[i] = True
            base[exacta] *= 1 + self.bono_frase
        return base, exacta

    def ranking(self, consulta: str, n: int | None = None) -> list[str]:
        """doc_id ordenados de mayor a menor puntaje (solo los que puntúan > 0)."""
        p, _ = self.puntajes(consulta)
        orden = np.argsort(-p, kind="stable")
        orden = orden[p[orden] > 0]
        return [self.ids[i] for i in (orden[:n] if n else orden)]

    # -- búsqueda con formato de resultado ----------------------------------
    def buscar(self, consulta: str, k: int = 10) -> list[dict]:
        if not consulta or not consulta.strip():
            return []
        p, exacta = self.puntajes(consulta)
        orden = np.argsort(-p, kind="stable")[:k]
        resaltar = self._terminos_resaltar(consulta)
        resultados = []
        for puesto, i in enumerate(orden, start=1):
            if p[i] <= 0:
                break
            aportes = self._aportes(consulta, i)
            clave = sorted(((t, v) for t, v in aportes.items() if v > 0),
                           key=lambda x: -x[1])[:6]
            resultados.append({
                "puesto": puesto,
                "doc_id": self.ids[i],
                "titulo": self.docs[i]["titulo"],
                "categorias": self.docs[i].get("categorias", []),
                "puntaje": round(float(p[i]), 4),
                "fragmento": self._fragmento(i, resaltar),
                "terminos_clave": [{"termino": t, "peso": round(float(v), 4)} for t, v in clave],
                "frase_exacta": bool(exacta[i]),
            })
        return resultados

    def _fragmento(self, i: int, resaltar: set[str]) -> dict:
        """Ventana de texto alrededor de la zona con más términos de la consulta."""
        palabras = self.docs[i]["texto"].split() or self.docs[i]["titulo"].split()
        marcas = [self._forma(re.sub(r"[^\w']", "", w)) in resaltar for w in palabras]
        if any(marcas) and len(palabras) > PALABRAS_FRAGMENTO:
            acumulado = np.convolve(marcas, np.ones(PALABRAS_FRAGMENTO, dtype=int), "valid")
            inicio = max(0, int(np.argmax(acumulado)) - 3)
        else:
            inicio = 0
        ventana = palabras[inicio:inicio + PALABRAS_FRAGMENTO]
        texto = " ".join(ventana)
        visibles = sorted({re.sub(r"[^\w']", "", w) for w, m in
                           zip(ventana, marcas[inicio:inicio + PALABRAS_FRAGMENTO]) if m} - {""})
        return {
            "texto": texto,
            "corte_inicio": inicio > 0,
            "corte_fin": inicio + PALABRAS_FRAGMENTO < len(palabras),
            "resaltar": visibles,
        }

    def info(self) -> dict:
        return {"metodo": self.nombre, "descripcion": self.descripcion}


# ---------------------------------------------------------------------------
# 1 y 2. Métodos del paper: conteo crudo sensible a mayúsculas
# ---------------------------------------------------------------------------
class _Conteo(Metodo):
    minusculas = False

    def _indexar(self):
        self.vec = CountVectorizer(lowercase=False, token_pattern=r"[A-Za-z0-9]+")
        self.F = self.vec.fit_transform(self.textos).tocsc().astype(float)
        self.vocab = self.vec.vocabulary_
        self.W = self._pesos()
        self.vocabulario = len(self.vocab)

    def _pesos(self):
        return self.F

    def _tokens_consulta(self, consulta):
        return [t for t in pp.tokenizar(consulta, minusculas=False) if t in self.vocab]

    def _puntajes_base(self, consulta):
        q = np.zeros(len(self.vocab))
        for t in self._tokens_consulta(consulta):
            q[self.vocab[t]] += 1
        return np.asarray(self.W @ q).ravel()

    def _aportes(self, consulta, i):
        aportes = {}
        for t in self._tokens_consulta(consulta):
            aportes[t] = aportes.get(t, 0.0) + self.W[i, self.vocab[t]]
        return aportes

    def _forma(self, palabra):
        return palabra

    def _terminos_resaltar(self, consulta):
        return set(self._tokens_consulta(consulta))


class Ingenuo(_Conteo):
    nombre = "ingenuo"
    descripcion = "Suma de frecuencias Σ f(w,d). Línea base de la Tabla 1 de Ramos."


class TfidfRamos(_Conteo):
    nombre = "tfidf_ramos"
    descripcion = "Σ f(w,d) × log(|D| / f(w,D)). Fórmula exacta del paper."

    def _pesos(self):
        n_docs = self.F.shape[0]
        df = np.diff(self.F.indptr)  # en CSC, documentos por columna
        self.idf = np.log(n_docs / np.maximum(df, 1))
        W = (self.F @ sparse.diags(self.idf)).tocsc()
        del self.F  # con los pesos basta para buscar
        return W


# ---------------------------------------------------------------------------
# 3. TF-IDF + coseno con todo el preprocesamiento
# ---------------------------------------------------------------------------
def analizador(texto: str) -> list[str]:
    tokens = pp.procesar(texto)
    return tokens + pp.bigramas(tokens)


class TfidfCoseno(Metodo):
    nombre = "tfidf_coseno"
    descripcion = ("TF-IDF con minúsculas, stopwords, stemming de Porter, bigramas "
                   "y sublinear_tf; ordena por similitud coseno.")

    def _indexar(self):
        self.vec = TfidfVectorizer(analyzer=analizador, sublinear_tf=True, norm="l2")
        self.X = self.vec.fit_transform(self.textos).tocsr()
        self.vocab = self.vec.vocabulary_
        self.vocabulario = len(self.vocab)

    def _vector_consulta(self, consulta):
        return self.vec.transform([consulta])

    def _puntajes_base(self, consulta):
        q = self._vector_consulta(consulta)
        if q.nnz == 0:
            return np.zeros(self.X.shape[0])
        return np.asarray((self.X @ q.T).todense()).ravel()

    def _aportes(self, consulta, i):
        q = self._vector_consulta(consulta).tocoo()
        nombres = self.vec.get_feature_names_out()
        mapa = _mapa_raices(consulta)
        fila = self.X[i]
        return {_mostrar(nombres[j], mapa): v * fila[0, j] for j, v in zip(q.col, q.data)}

    def _terminos_resaltar(self, consulta):
        return set(pp.procesar(consulta))


# ---------------------------------------------------------------------------
# 4. BM25 implementado con matrices dispersas (rápido para evaluar miles de
#    consultas). idf = ln((N - df + 0.5) / (df + 0.5) + 1), como en Lucene.
# ---------------------------------------------------------------------------
class BM25(Metodo):
    nombre = "bm25"
    descripcion = "Okapi BM25 (k1 = 1.5, b = 0.75) sobre tokens con stemming y sin stopwords."
    k1 = 1.5
    b = 0.75

    def _indexar(self):
        self.vec = CountVectorizer(analyzer=pp.procesar)
        F = self.vec.fit_transform(self.textos).tocsr().astype(float)
        self.vocab = self.vec.vocabulary_
        self.vocabulario = len(self.vocab)
        n_docs = F.shape[0]
        largo = np.asarray(F.sum(axis=1)).ravel()
        promedio = largo.mean()
        df = np.bincount(F.indices, minlength=F.shape[1])
        self.idf = np.log((n_docs - df + 0.5) / (df + 0.5) + 1)

        # Peso BM25 de cada término en cada documento, precalculado
        norma = self.k1 * (1 - self.b + self.b * largo / promedio)
        filas = np.repeat(np.arange(n_docs), np.diff(F.indptr))
        f = F.data
        datos = self.idf[F.indices] * f * (self.k1 + 1) / (f + norma[filas])
        self.W = sparse.csr_matrix((datos, F.indices, F.indptr), shape=F.shape).tocsc()

    def _tokens_consulta(self, consulta):
        return [t for t in pp.procesar(consulta) if t in self.vocab]

    def _puntajes_base(self, consulta):
        q = np.zeros(len(self.vocab))
        for t in self._tokens_consulta(consulta):
            q[self.vocab[t]] += 1
        return np.asarray(self.W @ q).ravel()

    def _aportes(self, consulta, i):
        mapa = _mapa_raices(consulta)
        aportes = {}
        for t in self._tokens_consulta(consulta):
            nombre = _mostrar(t, mapa)
            aportes[nombre] = aportes.get(nombre, 0.0) + self.W[i, self.vocab[t]]
        return aportes

    def _terminos_resaltar(self, consulta):
        return set(pp.procesar(consulta))


# ---------------------------------------------------------------------------
# Auxiliares: mostrar "coffee" en vez de la raíz "coffe"
# ---------------------------------------------------------------------------
def _mapa_raices(consulta: str) -> dict[str, str]:
    mapa = {}
    for palabra in pp.quitar_stopwords(pp.tokenizar(consulta)):
        mapa.setdefault(pp.raiz(palabra), palabra)
    return mapa


def _mostrar(termino: str, mapa: dict[str, str]) -> str:
    return " ".join(mapa.get(p, p) for p in termino.split())


def textos_normalizados(docs: list[dict]) -> list[str]:
    """Título + texto normalizados, con espacios a los lados para buscar la frase exacta."""
    return [" " + pp.normalizar(f"{d['titulo']} {d['texto']}") + " " for d in docs]


METODOS = {m.nombre: m for m in (Ingenuo, TfidfRamos, TfidfCoseno, BM25)}


def construir(nombre: str, docs: list[dict], **kwargs) -> Metodo:
    if nombre not in METODOS:
        raise ValueError(f"Método desconocido: {nombre}. Opciones: {list(METODOS)}")
    return METODOS[nombre](docs, **kwargs)
