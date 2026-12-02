---
title: Buscador TF-IDF
sdk: docker
app_port: 7860
---

# Buscador de documentos con TF-IDF

Proyecto final de **Tópicos Avanzados en Inteligencia Artificial** (Universidad La Salle, Arequipa).

Escribes una consulta en inglés y el sistema devuelve los documentos más relevantes, ordenados por puntaje. Para cada resultado muestra un fragmento con las palabras de la consulta resaltadas y cuánto pesó cada palabra. El trabajo parte del paper:

> Ramos, J. (2003). *Using TF-IDF to Determine Word Relevance in Document Queries*. Rutgers University.

**Demo:** https://buscador-tfidf.onrender.com

La demo usa el plan gratuito de Render: si nadie la visita durante unos 15 minutos se suspende, y la primera visita después tarda alrededor de un minuto en responder.

## Qué hace

Hay cuatro métodos de búsqueda con la misma interfaz `buscar(consulta, k)`:

| Método | Puntaje | Preprocesamiento |
|---|---|---|
| `ingenuo` | Σ f(w,d) | ninguno, sensible a mayúsculas (Tabla 1 del paper) |
| `tfidf_ramos` | Σ f(w,d) × log(\|D\| / f(w,D)) | ninguno, igual que el paper |
| `tfidf_coseno` | similitud coseno entre vectores TF-IDF | minúsculas, stopwords, stemming de Porter, bigramas, `sublinear_tf` |
| `bm25` | Okapi BM25, k1 = 1.5, b = 0.75 | minúsculas, stopwords, stemming de Porter |

Si el documento contiene la consulta completa, tal como se escribió, se marca como *frase exacta* y su puntaje sube un 10 %. Ese porcentaje se configura con `bono_frase`.

Hay dos corpus, los dos en inglés:

- **Reuters-21578** (NLTK): 10 788 noticias económicas de 1987. Es el corpus de la exposición del paper. Un documento cuenta como relevante si tiene la categoría objetivo de la consulta (por ejemplo, `coffee` para "the price of coffee in Colombia"). Las 18 consultas están en `data/consultas_reuters.json`.
- **Cranfield**: 1400 resúmenes de aerodinámica y 225 consultas con relevancias marcadas por expertos. Es el corpus del notebook de la Evidencia 3.

## Resultados

Los números salen de `python scripts/evaluar.py`, que los guarda en `resultados/metricas.json` y genera `resultados/comparacion.png`.

**Reuters-21578** (18 consultas)

| Método | P@10 | R@10 | MRR | MAP | nDCG@10 |
|---|---|---|---|---|---|
| ingenuo | 0.394 | 0.033 | 0.527 | 0.124 | 0.401 |
| tfidf_ramos | 0.700 | 0.070 | 0.835 | 0.293 | 0.714 |
| tfidf_coseno | 0.889 | 0.112 | 0.972 | 0.642 | 0.907 |
| bm25 | 0.911 | 0.108 | 1.000 | 0.657 | 0.929 |

**Cranfield** (225 consultas)

| Método | P@10 | R@10 | MRR | MAP | nDCG@10 |
|---|---|---|---|---|---|
| ingenuo | 0.026 | 0.034 | 0.086 | 0.029 | 0.033 |
| tfidf_ramos | 0.175 | 0.297 | 0.455 | 0.221 | 0.286 |
| tfidf_coseno | 0.235 | 0.388 | 0.532 | 0.298 | 0.373 |
| bm25 | 0.243 | 0.405 | 0.560 | 0.321 | 0.399 |

![Comparación de métodos](resultados/comparacion.png)

Cómo leer estos resultados:
- En Reuters, el Recall@10 es bajo en todos los métodos porque cada categoría tiene decenas o cientos de noticias y el top-10 solo puede traer 10.
- En Cranfield, el TF-IDF + coseno del notebook daba P@10 = 0.224. Con stemming, bigramas y `sublinear_tf` sube a 0.235.
- Con "the price of coffee in Colombia", el método ingenuo devuelve los mismos puntajes que la tabla de la exposición (131, 127, 121, 116, 116). Una prueba automática verifica que se mantengan.

## Instalación

Requiere Python 3.11 o superior.

```bash
git clone <url-del-repo>
cd buscador-tfidf
pip install -r requirements.txt
```

## Descargar los datos

```bash
python scripts/descargar_datos.py
```

El script descarga Reuters por NLTK y Cranfield desde GitHub. Guarda todo en `data/processed/` como archivos `.jsonl`: `reuters_docs`, `cranfield_docs` y `cranfield_consultas`.

## Correr la aplicación

```bash
uvicorn buscador.api:app --port 7860
```

Después se abre http://localhost:7860. La primera vez se construyen los índices y se guardan en `data/indice/`. Las siguientes veces solo se cargan desde ahí.

API:

| Ruta | Qué devuelve |
|---|---|
| `GET /api/buscar?q=...&k=10&metodo=bm25&corpus=reuters` | resultados con puntaje, fragmento, términos clave y frase exacta |
| `GET /api/comparar?q=...&a=ingenuo&b=bm25&corpus=reuters` | la misma consulta con dos métodos |
| `GET /api/metricas` | tabla de métricas por corpus y método |
| `GET /api/salud` | estado, número de documentos y tamaño del vocabulario |

## Pruebas y evaluación

```bash
pytest -q                   # pruebas automatizadas
python scripts/evaluar.py   # recalcula resultados/metricas.json y comparacion.png
```

GitHub Actions corre `pytest` en cada push (`.github/workflows/tests.yml`).

## Estructura del código

```
buscador-tfidf/
├── buscador/
│   ├── preprocesamiento.py  normalización, tokenización, stopwords, stemming, bigramas
│   ├── datos.py             carga de corpus y consultas de evaluación
│   ├── metodos.py           ingenuo, tfidf_ramos, tfidf_coseno, bm25
│   ├── indice.py            construcción y caché de índices
│   ├── evaluacion.py        P@k, R@k, MRR, MAP, nDCG@k
│   └── api.py               FastAPI + página web
├── web/                     index.html, app.js, styles.css
├── scripts/
│   ├── descargar_datos.py   obtención de datos
│   └── evaluar.py           comparación de métodos
├── data/consultas_reuters.json
├── resultados/              metricas.json, comparacion.png
├── tests/                   pytest
├── notebooks/               notebook de la Evidencia 3
└── Dockerfile               despliegue en Hugging Face Spaces
```

## Técnicas de NLP usadas

Normalización (minúsculas y limpieza de signos), tokenización, eliminación de stopwords, stemming de Porter, bigramas, ponderación TF-IDF y BM25, y similitud coseno.

## Despliegue

El `Dockerfile` instala las dependencias, descarga los datos, construye los índices y arranca `uvicorn` en el puerto 7860.

La demo está en Render como Web Service con runtime Docker, plan Free (512 MB de RAM) y la variable `PORT=7860`. Render vuelve a desplegar en cada push a `main`. La app ocupa unos 350 MB porque los cuatro índices de un corpus comparten una sola copia de los documentos.

El mismo `Dockerfile` sirve para Hugging Face Spaces con SDK Docker; el bloque YAML al inicio de este README configura el Space. Ese tipo de Space requiere el plan PRO.

## Integrantes

- José Carlos Machaca Vera
- Diego Alvarez Cruz
- Jhosep Mollapaza Morocco
