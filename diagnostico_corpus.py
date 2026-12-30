
from collections import Counter
from qdrant_client import QdrantClient
from config import *

client = QdrantClient(url=QDRANT_URL)

documentos = Counter()
offset = None

while True:

    puntos, offset = client.scroll(
        collection_name=COLLECTION_NAME,
        limit=100,
        offset=offset,
        with_payload=True,
        with_vectors=False
    )

    for punto in puntos:

        documento = punto.payload.get(
            "documento",
            "Sin documento identificado"
        )

        documentos[documento] += 1

    if offset is None:
        break

print("\nColección:", COLLECTION_NAME)

print("\nDOCUMENTOS INDEXADOS")

for documento, cantidad in documentos.items():

    print(f"{documento}: {cantidad} fragmentos")

print("\nTotal de documentos:", len(documentos))
print("Total de fragmentos:", sum(documentos.values()))
