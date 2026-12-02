import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from buscador.datos import DIR_PROC  # noqa: E402


# Corpus de juguete usado en varias pruebas (mismo del notebook, sección 6.2)
@pytest.fixture
def docs_juguete():
    textos = [
        "supersonic flow over a wing",
        "heat transfer on a wing surface",
        "wing flutter and wing vibration",
    ]
    return [{"doc_id": str(i + 1), "titulo": "", "texto": t, "categorias": []}
            for i, t in enumerate(textos)]


hay_datos = pytest.mark.skipif(
    not (DIR_PROC / "cranfield_docs.jsonl").exists(),
    reason="faltan datos: ejecutar scripts/descargar_datos.py",
)
