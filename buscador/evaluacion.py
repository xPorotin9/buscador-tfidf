"""Métricas de recuperación de información.

Todas reciben el ranking devuelto por el buscador (lista de doc_id en orden)
y el conjunto de documentos relevantes, y devuelven un valor entre 0 y 1.
"""
import math

import numpy as np


def precision_at_k(ranking, relevantes, k):
    """De los k primeros resultados, qué fracción es relevante."""
    if k <= 0:
        return 0.0
    return sum(d in relevantes for d in ranking[:k]) / k


def recall_at_k(ranking, relevantes, k):
    """De todos los relevantes, qué fracción aparece en los k primeros."""
    if not relevantes:
        return 0.0
    return sum(d in relevantes for d in ranking[:k]) / len(relevantes)


def reciprocal_rank(ranking, relevantes):
    """1 / puesto del primer relevante (0 si no aparece ninguno)."""
    for i, d in enumerate(ranking, start=1):
        if d in relevantes:
            return 1 / i
    return 0.0


def average_precision(ranking, relevantes):
    """Promedio de la precisión en cada puesto donde aparece un relevante."""
    if not relevantes:
        return 0.0
    aciertos, suma = 0, 0.0
    for i, d in enumerate(ranking, start=1):
        if d in relevantes:
            aciertos += 1
            suma += aciertos / i
    return suma / len(relevantes)


def ndcg_at_k(ranking, relevantes, k):
    """DCG del ranking dividido entre el DCG del ranking ideal (relevancia binaria)."""
    dcg = sum(1 / math.log2(i + 1) for i, d in enumerate(ranking[:k], start=1) if d in relevantes)
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(len(relevantes), k) + 1))
    return dcg / ideal if ideal else 0.0


def evaluar_metodo(metodo, consultas, k=10, profundidad=1000):
    """Promedia las métricas de un método sobre todas las consultas.

    Para MAP y MRR se mira el ranking hasta 'profundidad' documentos.
    """
    filas = []
    for c in consultas:
        rel = set(c["relevantes"])
        ranking = metodo.ranking(c["consulta"], profundidad)
        filas.append({
            "query_id": c["query_id"],
            f"precision@{k}": precision_at_k(ranking, rel, k),
            f"recall@{k}": recall_at_k(ranking, rel, k),
            "mrr": reciprocal_rank(ranking, rel),
            "map": average_precision(ranking, rel),
            f"ndcg@{k}": ndcg_at_k(ranking, rel, k),
        })
    claves = [x for x in filas[0] if x != "query_id"]
    promedio = {x: round(float(np.mean([f[x] for f in filas])), 4) for x in claves}
    return promedio, filas
