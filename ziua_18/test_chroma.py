import os
import chromadb
from dotenv import load_dotenv
from google import genai

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# 1. Pornim ChromaDB în memorie (temporar, doar pentru test)
chroma = chromadb.Client()
colectie = chroma.create_collection(name="test_rapid", metadata={"hnsw:space": "cosine"})

def fa_vector(text: str) -> list[float]:
    return client.models.embed_content(model="gemini-embedding-001", contents=text).embeddings[0].values

# 2. Salvăm 3 propoziții scurte în baza de date
propozitii = [
    "Programul de lucru începe la ora 09:00 și se termină la 17:30.",
    "Parola pentru Wi-Fi-ul oaspeților este Welcome2026!",
    "Decontul maxim pentru masa de prânz este 75 RON.",
    "Zile de concediu sutn 32 de zile"
]
for i, prop in enumerate(propozitii):
    colectie.upsert(ids=[f"id_{i}"], documents=[prop], embeddings=[fa_vector(prop)])

# 3. Căutăm după ÎNȚELES (fără cuvintele exacte!)
intrebare = "Cât pot să merg in vacanta?"
rezultate = colectie.query(query_embeddings=[fa_vector(intrebare)], n_results=2)

text_gasit = rezultate["documents"][0][0]
text_gasit2=rezultate["documents"][0][1]
distanta = rezultate["distances"][0][0]
print(f"Găsit (scor {1 - distanta:.2f}): {text_gasit} si {text_gasit2}")