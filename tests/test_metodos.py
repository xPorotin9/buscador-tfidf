import math

import numpy as np
import pytest

from buscador.metodos import METODOS, construir


# ---------------------------------------------------------------------------
# Fórmula de Ramos calculada a mano sobre el corpus de juguete
#   "wing" está en los 3 documentos -> log(3/3) = 0, no aporta nada
#   "supersonic" solo en el doc 1   -> 1 × log(3/1) = 1.0986
#   "flutter" solo en el doc 3      -> 1 × log(3/1)
# ---------------------------------------------------------------------------
def test_ramos_a_mano(docs_juguete):
    m = construir("tfidf_ramos", docs_juguete)
    p = m._puntajes_base("supersonic wing")
    assert p[0] == pytest.approx(math.log(3))
    assert p[1] == pytest.approx(0.0)
    assert p[2] == pytest.approx(0.0)


def test_ingenuo_cuenta_frecuencias(docs_juguete):
    m = construir("ingenuo", docs_juguete)
    p = m._puntajes_base("wing")
    assert list(p) == [1, 1, 2]  # el doc 3 dice "wing" dos veces


def test_ingenuo_es_sensible_a_mayusculas(docs_juguete):
    m = construir("ingenuo", docs_juguete)
    assert m._puntajes_base("Wing").sum() == 0


def test_coseno_pesos_entre_0_y_1(docs_juguete):
    m = construir("tfidf_coseno", docs_juguete)
    assert m.X.shape[0] == 3
    assert m.X.min() >= 0 and m.X.max() <= 1
    p, _ = m.puntajes("supersonic flow")
    assert np.all((p >= 0) & (p <= 1.0 + 1e-9))
    assert int(np.argmax(p)) == 0


def test_bm25_prefiere_el_documento_correcto(docs_juguete):
    m = construir("bm25", docs_juguete)
    assert m.buscar("heat transfer", 1)[0]["doc_id"] == "2"


@pytest.mark.parametrize("nombre", list(METODOS))
def test_buscar_devuelve_k_ordenados(nombre, docs_juguete):
    m = construir(nombre, docs_juguete)
    r = m.buscar("supersonic flutter vibration", 2)
    assert len(r) == 2
    puntajes = [x["puntaje"] for x in r]
    assert puntajes == sorted(puntajes, reverse=True)
    assert [x["puesto"] for x in r] == [1, 2]
    claves = {"doc_id", "titulo", "puntaje", "fragmento", "terminos_clave", "frase_exacta"}
    assert claves <= set(r[0])


@pytest.mark.parametrize("nombre", list(METODOS))
@pytest.mark.parametrize("consulta", ["", "   ", "zzzz qqqq", "!!!"])
def test_consultas_vacias_o_desconocidas_no_rompen(nombre, consulta, docs_juguete):
    assert construir(nombre, docs_juguete).buscar(consulta, 5) == []


def test_frase_exacta_suma_bonus(docs_juguete):
    m = construir("bm25", docs_juguete, bono_frase=0.5)
    sin = construir("bm25", docs_juguete, bono_frase=0.0)
    con_frase = m.buscar("heat transfer", 1)[0]
    assert con_frase["frase_exacta"] is True
    assert con_frase["puntaje"] == pytest.approx(sin.buscar("heat transfer", 1)[0]["puntaje"] * 1.5, rel=1e-3)


def test_terminos_clave_muestran_la_palabra_original(docs_juguete):
    r = construir("bm25", docs_juguete).buscar("vibrations", 1)
    assert r[0]["terminos_clave"][0]["termino"] == "vibrations"


def test_metodo_desconocido(docs_juguete):
    with pytest.raises(ValueError):
        construir("no_existe", docs_juguete)
