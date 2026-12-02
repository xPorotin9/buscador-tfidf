"""Comprobaciones de la sección 7 del notebook, ahora como pruebas automáticas."""
from buscador.datos import cargar_consultas, cargar_docs
from buscador.evaluacion import evaluar_metodo
from buscador.metodos import construir

from .conftest import hay_datos


@hay_datos
def test_cranfield_tamanos():
    assert len(cargar_docs("cranfield")) == 1400
    consultas = cargar_consultas("cranfield")
    assert len(consultas) == 225
    assert sum(len(c["relevantes"]) for c in consultas) == 1612


@hay_datos
def test_reuters_tamano():
    docs = cargar_docs("reuters")
    assert len(docs) == 10788
    assert all(d["categorias"] for d in docs)


@hay_datos
def test_coseno_cranfield_supera_linea_base_del_notebook():
    docs = cargar_docs("cranfield")
    m = construir("tfidf_coseno", docs)
    assert m.X.shape[0] == 1400
    r = m.buscar("supersonic flow over a wing", 5)
    assert len(r) == 5
    assert "supersonic" in r[0]["titulo"]
    promedio, _ = evaluar_metodo(m, cargar_consultas("cranfield"))
    assert promedio["precision@10"] > 0.22  # el notebook de la Evidencia 3 daba 0.224


@hay_datos
def test_orden_de_metodos_en_reuters():
    """Lo que mostró la exposición: ingenuo < Ramos < coseno, y BM25 arriba."""
    docs = cargar_docs("reuters")
    consultas = cargar_consultas("reuters")
    p = {n: evaluar_metodo(construir(n, docs), consultas)[0]["precision@10"]
         for n in ("ingenuo", "tfidf_ramos", "tfidf_coseno", "bm25")}
    assert p["ingenuo"] < p["tfidf_ramos"] < p["tfidf_coseno"]
    assert p["bm25"] >= p["tfidf_ramos"]


@hay_datos
def test_ingenuo_replica_tabla_de_la_exposicion():
    """Diapositiva 3: el primer resultado ingenuo suma 131 y no es de café."""
    r = construir("ingenuo", cargar_docs("reuters")).buscar("the price of coffee in Colombia", 5)
    assert [x["puntaje"] for x in r] == [131, 127, 121, 116, 116]
