"""Técnicas de NLP usadas por el buscador.

Normalización (minúsculas y limpieza de signos), tokenización, eliminación de
stopwords, stemming de Porter y n-gramas. Cada método de búsqueda combina
estas piezas según lo que necesita (el ingenuo y el de Ramos usan solo la
tokenización, para replicar el paper tal cual).
"""
import re
from functools import lru_cache

from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

STOPWORDS = frozenset(ENGLISH_STOP_WORDS)
_stemmer = PorterStemmer()
_PATRON_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def normalizar(texto: str) -> str:
    """Minúsculas y signos de puntuación convertidos en espacios."""
    texto = texto.lower()
    texto = re.sub(r"[^a-z0-9'\s]", " ", texto)
    return " ".join(texto.split())


def tokenizar(texto: str, minusculas: bool = True) -> list[str]:
    """Divide en palabras. Con minusculas=False respeta mayúsculas, como el paper."""
    if minusculas:
        return _PATRON_TOKEN.findall(texto.lower())
    return re.findall(r"[A-Za-z0-9]+", texto)


@lru_cache(maxsize=200_000)
def raiz(palabra: str) -> str:
    """Stemming de Porter: drugs -> drug, prices -> price."""
    return _stemmer.stem(palabra)


def quitar_stopwords(tokens: list[str]) -> list[str]:
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


def procesar(texto: str) -> list[str]:
    """Cadena completa: normalizar, tokenizar, quitar stopwords y stemming."""
    return [raiz(t) for t in quitar_stopwords(tokenizar(texto))]


def bigramas(tokens: list[str]) -> list[str]:
    return [f"{a} {b}" for a, b in zip(tokens, tokens[1:])]
