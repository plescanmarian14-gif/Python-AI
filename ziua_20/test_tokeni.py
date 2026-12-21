import os
from pathlib import Path
from dotenv import load_dotenv
from google import genai

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(dotenv_path=BASE_DIR / ".env", override=True)

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY", "").strip())

response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents="Explică în 2 propoziții ce este un fișier JSONL.",
)

print("Răspuns:", response.text)
print("-" * 40)

if response.usage_metadata:
    print("Tokeni prompt:", response.usage_metadata.prompt_token_count)
    candidates = response.usage_metadata.candidates_token_count
    total = response.usage_metadata.total_token_count
    print("Tokeni răspuns:", candidates)
    print("Total tokeni:", total)
    print(f"Procent răspuns: {round(candidates / total * 100, 1)}%")