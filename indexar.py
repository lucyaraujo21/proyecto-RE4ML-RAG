
from pathlib import Path
import uuid
import requests

from pypdf import PdfReader
from qdrant_client import QdrantClient, models
from config import *


client = QdrantClient(url=QDRANT_URL)

PAPERS = Path(__file__).resolve().parent / "data" / "papers"


# 1. Generación de embeddings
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
    vector = respuesta.json()["embeddings"][0]

    if len(vector) != VECTOR_SIZE:
        raise ValueError("Dimensión incorrecta")

    return vector


# 2. Segmentación de texto
def segmentar(texto):

    palabras = texto.split()
    fragmentos = []
    inicio = 0

    while inicio < len(palabras):

        fin = inicio + CHUNK_SIZE

        fragmentos.append(
            " ".join(palabras[inicio:fin])
        )

        if fin >= len(palabras):
            break

        inicio += CHUNK_SIZE - CHUNK_OVERLAP

    return fragmentos


# 3. Identificación de documentos
archivos = sorted(PAPERS.glob("*.pdf"))

if not archivos:
    raise SystemExit("No se encontraron archivos PDF")


# 4. Creación de la colección
if not client.collection_exists(COLLECTION_NAME):

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(
            size=VECTOR_SIZE,
            distance=models.Distance.COSINE
        )
    )


# 5. Procesamiento de artículos
total = 0

for archivo in archivos:

    print(f"\nProcesando: {archivo.name}")

    lector = PdfReader(archivo)

    for pagina, contenido in enumerate(
        lector.pages, start=1
    ):

        texto = contenido.extract_text() or ""

        if not texto.strip():
            print(f"Página {pagina} sin texto")
            continue

        fragmentos = segmentar(texto)
        puntos = []

        for numero, fragmento in enumerate(fragmentos):

            vector = generar_embedding(fragmento)

            identificador = str(uuid.uuid5(
                uuid.NAMESPACE_URL,
                f"{archivo.name}:{pagina}:{numero}"
            ))

            puntos.append(
                models.PointStruct(
                    id=identificador,
                    vector=vector,
                    payload={
                        "documento": archivo.name,
                        "pagina": pagina,
                        "fragmento": numero,
                        "texto": fragmento
                    }
                )
            )

        client.upsert(
            collection_name=COLLECTION_NAME,
            points=puntos,
            wait=True
        )

        total += len(puntos)

        print(
            f"Página {pagina}: "
            f"{len(puntos)} fragmentos"
        )

    print("Documento indexado correctamente")


print(f"\nTotal de fragmentos procesados: {total}")

cantidad = client.count(
    collection_name=COLLECTION_NAME,
    exact=True
)

print("Puntos almacenados:", cantidad.count)
