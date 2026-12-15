import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

from text import rezultat

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# 1. Unealta ta Python (AI-ul citește numele, tipurile și docstring-ul)
def verifica_stoc(produs: str) -> str:
    """Verifică câte bucăți dintr-un produs mai sunt în depozit."""
    depozit = {"laptop": 4, "mouse": 0, "tastatura": 12,"monitor":7}
    bucati = depozit.get(produs.lower(), 0)
    return f"Produsul '{produs}' are {bucati} bucăți în stoc."

def calculeaza_reducere(pret:float,procent:int)->str:
    """Spune cat costa produsul"""
    pret_actual=pret-(procent*pret)/100
    return f"Pretul produsului este{pret_actual}"

# 2. Întrebarea către Gemini (îi punem unealta la dispoziție)
intrebare = "Mai aveti monitoare si la ce pret si daca au reduceri?"
raspuns = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents=intrebare,
    config=types.GenerateContentConfig(tools=[verifica_stoc,calculeaza_reducere]),
)

UNELTE={
    "verifica_stoc":verifica_stoc,
    "calculeaza_reducere":calculeaza_reducere
}
# 3. Dacă AI-ul cere să ruleze funcția, o executăm noi și îi dăm rezultatul
if raspuns.function_calls:
    apel = raspuns.function_calls[0]
    functie_aleaza=UNELTE[apel.name]
    rezultat_functie=functie_aleaza(**apel.args)
    final = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=f"Întrebare: {intrebare}\nRezultat din sistem: {rezultat_functie}\nRăspunde scurt clientului. {rezultat}",
    )
    print(final.text)
else:
    print(raspuns.text)