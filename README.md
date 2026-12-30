# RE4ML-RAG

Sistema RAG (*Retrieval-Augmented Generation*) local orientado a apoyar el análisis documental en **Ingeniería de Requisitos para sistemas con Machine Learning (RE4ML)**.

Utiliza [Ollama](https://ollama.com/) para generar embeddings (`bge-m3`) y respuestas con un modelo de lenguaje local (`qwen2.5:7b-instruct-q4_K_M`), y [Qdrant](https://qdrant.tech/) como base de datos vectorial.

## Estructura del proyecto

```text
RE4ML-RAG/
├── config.py                  # Configuración centralizada (URLs, modelos, parámetros)
├── prueba_conexion.py         # Verifica conexión con Ollama y Qdrant
├── prueba_vectorial.py        # Prueba básica de embeddings y búsqueda vectorial
├── indexar.py                 # Extracción de PDF, segmentación e indexación en Qdrant
├── diagnostico_corpus.py      # Resumen de documentos y fragmentos indexados
├── consulta_semantica.py      # Búsqueda semántica interactiva sin generación LLM
├── evaluar_recuperacion.py    # Evaluación exacta de recuperación (Top-20 y por documento)
├── rag.py                     # Pipeline RAG con criterios de análisis RE4ML (formato A-E)
├── rag_v2.py                  # Variante RAG con instrucciones simplificadas
├── rag_diversificado.py       # RAG con diversificación de fuentes por documento
├── rag_contextualizado.py     # RAG diversificado con contexto RE4ML ampliado (formato A-F)
├── rag_filtrado.py            # RAG con filtro por documento específico en Qdrant
├── data/
│   └── papers/                # Carpeta para artículos PDF (ignorados por .gitignore)
├── experiments/               # Salidas de experimentos (Q01_C.txt ... Q06_E.txt)
├── requirements.txt           # Dependencias de Python
└── README.md
```

## Requisitos previos

- **Python 3**
- **Ollama** ejecutándose en `http://localhost:11434` con los modelos descargados:
  ```bash
  ollama pull bge-m3
  ollama pull qwen2.5:7b-instruct-q4_K_M
  ```
- **Qdrant** ejecutándose en `http://localhost:6333` (por ejemplo, vía Docker o binario local).

## Instalación

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Uso rápido

1. Coloca los artículos PDF a analizar dentro de `data/papers/`.
   *(Los archivos `*.pdf` están excluidos en `.gitignore` por peso y posibles derechos de autor.)*
2. Verifica la conexión con Ollama y Qdrant:
   ```bash
   python prueba_conexion.py
   ```
3. *(Opcional)* Ejecuta la prueba vectorial básica:
   ```bash
   python prueba_vectorial.py
   ```
4. Indexa los documentos PDF en Qdrant:
   ```bash
   python indexar.py
   ```
5. Revisa el estado del corpus indexado:
   ```bash
   python diagnostico_corpus.py
   ```
6. Ejecuta consultas semánticas, evaluación o cualquiera de las variantes RAG:
   ```bash
   python consulta_semantica.py
   python evaluar_recuperacion.py
   python rag.py
   python rag_v2.py
   python rag_diversificado.py
   python rag_contextualizado.py
   python rag_filtrado.py
   ```
   > Nota: en `rag_filtrado.py`, ajusta la variable `documento_objetivo` para filtrar por el PDF deseado.

## Configuración (`config.py`)

| Parámetro | Valor por defecto | Descripción |
| --- | --- | --- |
| `OLLAMA_URL` | `http://localhost:11434` | URL del servidor local de Ollama |
| `QDRANT_URL` | `http://localhost:6333` | URL de la instancia de Qdrant |
| `EMBEDDING_MODEL` | `bge-m3` | Modelo usado para generar embeddings |
| `LLM_MODEL` | `qwen2.5:7b-instruct-q4_K_M` | Modelo de lenguaje para generación de respuestas |
| `COLLECTION_NAME` | `re4ml_papers_v2` | Nombre de la colección en Qdrant |
| `VECTOR_SIZE` | `1024` | Dimensión de los vectores de embedding |
| `CHUNK_SIZE` | `200` | Número de palabras por fragmento |
| `CHUNK_OVERLAP` | `40` | Solapamiento en palabras entre fragmentos |
| `TOP_K` | `5` | Fragmentos finales enviados al LLM o mostrados |
| `CANDIDATE_K` | `20` | Candidatos iniciales en recuperación diversificada |
| `MAX_PER_DOCUMENT` | `3` | Máximo de fragmentos por documento al diversificar |
