import json
import time
from datetime import datetime
from pathlib import Path


LOG_FILE = Path(__file__).resolve().parent / "ai_logs.jsonl"

def salveaza_log(actiune: str, durata_sec: float, status: str, detalii: str = "",model:str="gemini-3.5-flash-lite") -> None:
    """Salvează un eveniment JSON pe o singură linie (format JSONL)."""
    eveniment = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "actiune": actiune,
        "durata_sec": round(durata_sec, 3),
        "status": status,
        "detalii": detalii,
        "model":model
    }
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(eveniment, ensure_ascii=False) + "\n")

def citeste_medie_latenta() -> float:
    """Citește toate liniile din ai_logs.jsonl și returnează media durata_sec."""
    if not LOG_FILE.exists():
        return 0.0

    durate = []
    with LOG_FILE.open("r", encoding="utf-8") as f:
        for linie in f:
            linie = linie.strip()
            if not linie:
                continue
            try:
                eveniment = json.loads(linie)
                if "durata_sec" in eveniment:
                    durate.append(float(eveniment["durata_sec"]))
            except json.JSONDecodeError:
                continue

    if not durate:
        return 0.0
    return round(sum(durate) / len(durate), 3)

# Simulăm un apel AI cronometrat
start = time.perf_counter()
time.sleep(0.4)  # simulăm așteptarea de la Gemini
durata = time.perf_counter() - start

salveaza_log("chat_rag", durata, "ok", "A folosit search_in_proceeding",model="gemini-2.5-pro")
print("Log salvat în:", LOG_FILE)
print("Media",citeste_medie_latenta(),"sec")