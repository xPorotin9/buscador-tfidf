from buscador import preprocesamiento as pp


def test_minusculas_y_signos():
    assert pp.normalizar("The PRICE of Coffee, in Colombia!") == "the price of coffee in colombia"


def test_tokenizar_respeta_mayusculas_si_se_pide():
    assert pp.tokenizar("Coffee coffee", minusculas=False) == ["Coffee", "coffee"]
    assert pp.tokenizar("Coffee coffee") == ["coffee", "coffee"]


def test_quita_stopwords():
    assert pp.quitar_stopwords(["the", "price", "of", "coffee", "in", "colombia"]) == ["price", "coffee", "colombia"]


def test_stemming():
    assert pp.raiz("drugs") == "drug"
    assert pp.raiz("prices") == pp.raiz("price")


def test_procesar_cadena_completa():
    assert pp.procesar("The trafficking of drugs in Colombia") == ["traffick", "drug", "colombia"]


def test_bigramas():
    assert pp.bigramas(["boundari", "layer", "heat"]) == ["boundari layer", "layer heat"]
