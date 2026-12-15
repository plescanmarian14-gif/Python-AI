import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# 1. Formularul tău Pydantic
class RecenzieProdus(BaseModel):
    produs: str = Field(description="Numele produsului")
    nota: int = Field(description="Nota de la 1 la 5")
    este_multumit: bool = Field(description="True dacă clientul e mulțumit")
    puncte_tari:list[str]=Field(description="Lista cu lucruri bune mentionate in text...")

# 2. Textul pe care îl trimiți la AI
text_client = "Am luat un laptop Lenovo ieri. E super lent și bateria ține 5 ore, îi dau 1 stele!"

# 3. Cererea către Gemini cu formularul impus
raspuns = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents=text_client,
    config=types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=RecenzieProdus,
    ),
)

# 4. Transformi textul în obiect Python și îl folosești
rezultat = RecenzieProdus.model_validate_json(raspuns.text)
print("Produs:", rezultat.produs)
print("Notă:", rezultat.nota)
print("Puncte tari:",rezultat.puncte_tari)

if rezultat.este_multumit:
    print("Craciun Fericit!")
else:
    print("Alerta: Client nemultumit!")