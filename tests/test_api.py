import os

import pytest
from fastapi.testclient import TestClient

from .conftest import hay_datos

os.environ["BUSCADOR_PRECALENTAR"] = "0"
from buscador.api import app  # noqa: E402

pytestmark = hay_datos


@pytest.fixture(scope="module")
def cliente():
    with TestClient(app) as c:
        yield c


def test_salud(cliente):
    r = cliente.get("/api/salud")
    assert r.status_code == 200
    datos = r.json()
    assert datos["estado"] == "ok"
    assert datos["corpus"]["cranfield"]["documentos"] == 1400


def test_buscar(cliente):
    r = cliente.get("/api/buscar", params={"q": "heat transfer in boundary layer", "k": 7,
                                           "metodo": "bm25", "corpus": "cranfield"})
    assert r.status_code == 200
    res = r.json()["resultados"]
    assert len(res) == 7
    assert res[0]["puntaje"] >= res[-1]["puntaje"]


def test_buscar_vacio(cliente):
    r = cliente.get("/api/buscar", params={"q": "", "corpus": "cranfield"})
    assert r.status_code == 200
    assert r.json()["resultados"] == []


def test_parametros_invalidos(cliente):
    assert cliente.get("/api/buscar", params={"q": "wing", "metodo": "xx", "corpus": "cranfield"}).status_code == 400
    assert cliente.get("/api/buscar", params={"q": "wing", "corpus": "xx"}).status_code == 400
    assert cliente.get("/api/buscar", params={"q": "wing", "k": 0}).status_code == 422


def test_comparar(cliente):
    r = cliente.get("/api/comparar", params={"q": "wing", "a": "ingenuo", "b": "bm25", "corpus": "cranfield"})
    assert r.status_code == 200
    assert {"a", "b"} == set(r.json())


def test_metricas(cliente):
    r = cliente.get("/api/metricas")
    if r.status_code == 404:
        pytest.skip("todavía no se ejecutó scripts/evaluar.py")
    assert set(r.json()["corpus"]) == {"reuters", "cranfield"}


def test_pagina(cliente):
    r = cliente.get("/")
    assert r.status_code == 200
    assert "Buscador TF-IDF" in r.text
