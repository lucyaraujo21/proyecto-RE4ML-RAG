
import requests
from qdrant_client import QdrantClient, models

# Configuración
OLLAMA_URL = "http://localhost:11434"
QDRANT_URL = "http://localhost:6333"
COLLECTION = "re4ml_prueba"
MODEL = "bge-m3"

# Conexión a Qdrant
client = QdrantClient(url=QDRANT_URL)


def generar_embedding(texto):
    respuesta = requests.post(
        f"{OLLAMA_URL}/api/embed",
        json={
            "model": MODEL,
            "input": texto
        },
        timeout=120
    )

    respuesta.raise_for_status()
    return respuesta.json()["embeddings"][0]


# Crear colección vectorial
if not client.collection_exists(COLLECTION):

    client.create_collection(
        collection_name=COLLECTION,
        vectors_config=models.VectorParams(
            size=1024,
            distance=models.Distance.COSINE
        )
    )

    print("Colección creada correctamente")


# Datos de ejemplo
documentos = [
    "Requirements elicitation for machine learning systems.",
    "Validation of requirements for probabilistic models.",
    "Relational database normalization and SQL queries."
]


# Generar y almacenar embeddings
for i, texto in enumerate(documentos, start=1):

    vector = generar_embedding(texto)

    client.upsert(
        collection_name=COLLECTION,
        points=[
            models.PointStruct(
                id=i,
                vector=vector,
                payload={"texto": texto}
            )
        ],
        wait=True
    )

    print(f"Documento {i} almacenado")


# Consulta semántica
pregunta = "How to validate requirements in ML systems?"

vector_consulta = generar_embedding(pregunta)

resultados = client.query_points(
    collection_name=COLLECTION,
    query=vector_consulta,
    limit=3
).points


# Mostrar resultados
print("\nConsulta:", pregunta)

for resultado in resultados:

    print("\nDocumento:", resultado.payload["texto"])
    print("Similitud:", resultado.score)
