
import requests
from qdrant_client import QdrantClient
from config import *

client = QdrantClient(url=QDRANT_URL)


def generar_embedding(texto):

    respuesta = requests.post(
        f"{OLLAMA_URL}/api/embed",
        json={
            "model": EMBEDDING_MODEL,
            "input": texto
        },
        timeout=300
    )

    respuesta.raise_for_status()

    return respuesta.json()["embeddings"][0]


# 1. Capturar consulta
pregunta = input("Escribe tu consulta: ").strip()

if not pregunta:
    raise SystemExit("La consulta está vacía")


# 2. Generar embedding de la consulta
vector_consulta = generar_embedding(pregunta)


# 3. Recuperar fragmentos relevantes
resultados = client.query_points(
    collection_name=COLLECTION_NAME,
    query=vector_consulta,
    limit=TOP_K,
    with_payload=True
).points


# 4. Presentar los resultados
for i, resultado in enumerate(resultados, start=1):

    datos = resultado.payload

    print("\n" + "=" * 60)
    print(f"RESULTADO {i}")
    print(f"Similitud: {resultado.score:.4f}")
    print(f"Documento: {datos['documento']}")
    print(f"Página PDF: {datos['pagina']}")
    print(f"Fragmento: {datos['fragmento']}")
    print("\nContenido:")
    print(datos["texto"])
