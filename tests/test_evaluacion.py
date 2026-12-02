import math

import pytest

from buscador import evaluacion as ev

# Top-10 con 3 aciertos (puestos 2, 5 y 9) y 5 relevantes en total
RANKING = ["a", "R1", "b", "c", "R2", "d", "e", "f", "R3", "g"]
RELEVANTES = {"R1", "R2", "R3", "R4", "R5"}


def test_precision_at_10():
    assert ev.precision_at_k(RANKING, RELEVANTES, 10) == pytest.approx(0.3)


def test_recall_at_10():
    assert ev.recall_at_k(RANKING, RELEVANTES, 10) == pytest.approx(0.6)


def test_reciprocal_rank():
    assert ev.reciprocal_rank(RANKING, RELEVANTES) == pytest.approx(0.5)
    assert ev.reciprocal_rank(["x", "y"], RELEVANTES) == 0.0


def test_average_precision():
    esperado = (1 / 2 + 2 / 5 + 3 / 9) / 5
    assert ev.average_precision(RANKING, RELEVANTES) == pytest.approx(esperado)


def test_ndcg():
    dcg = 1 / math.log2(3) + 1 / math.log2(6) + 1 / math.log2(10)
    ideal = sum(1 / math.log2(i + 1) for i in range(1, 6))
    assert ev.ndcg_at_k(RANKING, RELEVANTES, 10) == pytest.approx(dcg / ideal)


def test_ranking_perfecto_vale_1():
    rel = {"a", "b"}
    for valor in (ev.precision_at_k(["a", "b"], rel, 2), ev.recall_at_k(["a", "b"], rel, 2),
                  ev.reciprocal_rank(["a", "b"], rel), ev.average_precision(["a", "b"], rel),
                  ev.ndcg_at_k(["a", "b"], rel, 2)):
        assert valor == pytest.approx(1.0)
