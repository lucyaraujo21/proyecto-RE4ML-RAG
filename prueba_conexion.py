import requests
from qdrant_client import QdrantClient

# Verificar Ollama
respuesta = requests.get(
    "http://localhost:11434/api/tags",
    timeout=10
)

respuesta.raise_for_status()

print("Ollama conectado correctamente")

for modelo in respuesta.json()["models"]:
    print("Modelo:", modelo["name"])

# Verificar Qdrant
cliente = QdrantClient(
    url="http://localhost:6333"
)

colecciones = cliente.get_collections()

print("Qdrant conectado correctamente")
print("Colecciones:", colecciones)