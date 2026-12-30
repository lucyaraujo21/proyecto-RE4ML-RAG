
import requests

from collections import defaultdict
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


pregunta = input("Escribe tu consulta: ").strip()

if not pregunta:
    raise SystemExit("La consulta está vacía")


# Cantidad total de puntos
total = client.count(
    collection_name=COLLECTION_NAME,
    exact=True
).count


# Recuperar todos los fragmentos
vector = generar_embedding(pregunta)

resultados = client.query_points(
    collection_name=COLLECTION_NAME,
    query=vector,
    limit=total,
    with_payload=True,
    search_params={"exact": True}
).points


print("\nCOLECCIÓN:", COLLECTION_NAME)

print("\nTOP-20 GLOBAL")

por_documento = defaultdict(list)

for posicion, resultado in enumerate(resultados, start=1):

    datos = resultado.payload
    documento = datos["documento"]

    por_documento[documento].append(
        (posicion, resultado)
    )

    if posicion <= 20:

        print(
            f"{posicion:3d} | "
            f"{documento} | "
            f"Página: {datos['pagina']} | "
            f"Similitud: {resultado.score:.4f}"
        )


# Análisis independiente por documento
print("\nMEJORES FRAGMENTOS POR DOCUMENTO")

for documento, registros in por_documento.items():

    print("\n" + "=" * 60)
    print("Documento:", documento)

    for posicion, resultado in registros[:3]:

        print(f"\nPosición global: {posicion}")
        print(f"Similitud: {resultado.score:.4f}")
        print("Página:", resultado.payload["pagina"])
        print("Texto:")
        print(resultado.payload["texto"])


print("\nTotal de fragmentos evaluados:", len(resultados))
