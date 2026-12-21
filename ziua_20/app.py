import json
import os
import time
from datetime import datetime
from pathlib import Path

import chromadb
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from pypdf import PdfReader


# 1. Configurare mediu & client Gemini
BASE_DIR = Path(__file__).resolve().parent
env_local = BASE_DIR / ".env"
load_dotenv(dotenv_path=env_local, override=True)
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY", "").strip()
if not api_key:
    try:
        api_key=str(st.secrets.get("GEMINI_API_KEY","")).strip()
    except Exception:
        api_key=""
if not api_key:
    st.error("Lipseste cheia")
    st.stop()

client = genai.Client(api_key=api_key)

# 2. Inițializare ChromaDB & fișiere operaționale JSON
cale_db = str(BASE_DIR / "vectorial_base")
chroma_client = chromadb.PersistentClient(path=cale_db)
collection = chroma_client.get_or_create_collection(
    name="company_document",
    metadata={"hnsw:space": "cosine"},
)

TICHETE_FILE = BASE_DIR / "tichete.json"
DECONTURI_FILE = BASE_DIR / "deconturi.json"
LOG_FILE=BASE_DIR / "ai_logs.jsonl"

st.set_page_config(page_title="Enterprise AI Assistant", page_icon="🚀", layout="wide")
st.title("🚀 Enterprise AI Assistant — RAG, Vision & Automatizare")


# 3. Contract de date Pydantic pentru bonuri fiscale
class DateBonFiscal(BaseModel):
    furnizor: str = Field(description="Numele comerciantului de pe bon")
    data_bon: str = Field(description="Data emisă pe bon (YYYY-MM-DD) sau Necunoscută")
    produse: list[str] = Field(description="Lista produselor de pe bon")
    suma_totala: float = Field(description="Suma totală de plată")
    moneda: str = Field(description="Moneda bonului (ex: RON, EUR)")
    contine_alcool: bool = Field(description="True dacă există băuturi alcoolice pe bon, altfel False")


# 4. Funcții utilitare (JSON, Chunking, Embeddings, PDF, Retry)
def incarca_json(cale: Path) -> list[dict]:
    if cale.exists():
        try:
            return json.loads(cale.read_text(encoding="utf-8"))
        except Exception:
            return []
    return []


def salveaza_json(cale: Path, date: list[dict]) -> None:
    cale.write_text(json.dumps(date, indent=2, ensure_ascii=False), encoding="utf-8")


def upload_and_share(text: str, size: int = 500, overlap: int = 80) -> list[str]:
    pieces = []
    for i in range(0, len(text), size - overlap):
        pieces.append(text[i : i + size])
    return pieces


def obtain_vector(text: str) -> list[float]:
    answer = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
    )
    return answer.embeddings[0].values


def extract_text_pdf(uploader_file) -> str:
    reader = PdfReader(uploader_file)
    text_complet = []
    for nr_page, page in enumerate(reader.pages, start=1):
        text_page = page.extract_text() or ""
        text_complet.append(f"[Pagina {nr_page}]\n{text_page}")
    return "\n".join(text_complet)


def apeleaza_gemini_cu_retry(contents, config=None, incercari: int = 3):
    for i in range(incercari):
        try:
            return client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=contents,
                config=config,
            )
        except Exception as e:
            if "503" in str(e) and i < incercari - 1:
                time.sleep(2 * (i + 1))
                continue
            raise e

def salveaza_log(
        actiune:str,
        durata_sec:float,
        status:str,
        detalii:str="",
        model:str="gemini-3.5-flash-lite",
        tokeni:int=0,
)->None:
    """ SALVEAZA UN EVENIMENT JSON PE O SINGURA LINIE"""
    eveniment={
        "timestamp":datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "actiune":actiune,
        "durata_sec":round(durata_sec,3),
        "status":status,
        "model":model,
        "detalii":detalii,
        "tokeni":tokeni,
    }
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(eveniment,ensure_ascii=False)+"\n")

def citeste_loguri()->list[dict]:
    """Citeste toate logurile valide din ai_logs.jsonl."""
    if not LOG_FILE.exists():
        return []
    loguri=[]
    with LOG_FILE.open("r",encoding="utf-8") as f:
        for linie in f:
            linie=linie.strip()
            if not linie:
                continue
            try:
                loguri.append(json.loads(linie))
            except json.JSONDecodeError:
                continue
    return loguri

def citeste_medie_latenta()->float:
    """calculeaza media campului de durata_sec din toate logurile"""
    loguri=citeste_loguri()
    durate=[float(l["durata_sec"]) for l in loguri if "durata_sec" in l]
    if not durate:
        return 0.0
    return round(sum(durate)/len(durate),3)
# 5. Inițializare sesiune & Sidebar
if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("📂 1. Baza de Cunoștințe")
    upload_files = st.file_uploader(
        "Încarcă documente (.pdf, .txt, .md)",
        accept_multiple_files=True,
        type=["pdf", "txt", "md"],
    )
    if st.button("Indexează în ChromaDB"):
        if upload_files:
            with st.spinner("Se indexează documentele..."):
                for f in upload_files:
                    content = extract_text_pdf(f) if f.name.endswith(".pdf") else f.getvalue().decode("utf-8")
                    scraps = upload_and_share(content)
                    for idx, frag in enumerate(scraps):
                        vec = obtain_vector(frag)
                        collection.upsert(
                            ids=[f"{f.name}_chunk_{idx}"],
                            documents=[frag],
                            embeddings=[vec],
                            metadatas=[{"sursa": f.name}],
                        )
            st.success("Documente indexate!")
            st.rerun()
        else:
            st.warning("Încarcă cel puțin un fișier.")

    date_db = collection.get(include=["metadatas"])
    fisiere_salvate = sorted(
        {meta["sursa"] for meta in date_db["metadatas"] if meta and "sursa" in meta}
    )

    optiuni_cautare = ["Toate documentele"] + fisiere_salvate
    fisier_selectat = st.selectbox("🔍 Caută doar în:", optiuni_cautare)

    if fisiere_salvate:
        with st.expander("🗑️ Administrare documente"):
            fisier_de_sters = st.selectbox("Document de șters:", fisiere_salvate)
            if st.button("Șterge documentul"):
                collection.delete(where={"sursa": fisier_de_sters})
                st.success(f"Șters: {fisier_de_sters}")
                st.rerun()

    st.divider()
    st.header("🖼️ 2. Atașament Vizual")
    imagine_incarcata = st.file_uploader(
        "Încarcă o imagine (bon, eroare, diagramă)",
        type=["png", "jpg", "jpeg", "webp"],
        key="vision_uploader",
    )
    if imagine_incarcata:
        st.image(imagine_incarcata, caption="Imagine activă", use_container_width=True)

    st.divider()
    col_m1, col_m2 = st.columns(2)
    col_m1.metric("Fragmente DB", collection.count())
    col_m2.metric("Tichete", len(incarca_json(TICHETE_FILE)))

    if st.button("Resetează chat"):
        st.session_state.messages = []
        st.rerun()


# 6. Uneltele AI (Tools pentru Function Calling)
def search_in_proceeding(question: str) -> str:
    """Caută informații relevante în baza de date vectorială a documentelor companiei."""
    if collection.count() == 0:
        return "Baza de date este goală."
    vec_question = obtain_vector(question)
    query_kwargs = {"query_embeddings": [vec_question], "n_results": 3}
    if fisier_selectat != "Toate documentele":
        query_kwargs["where"] = {"sursa": fisier_selectat}

    results = collection.query(**query_kwargs)
    rezultate_relevante = []
    for doc, meta, dist in zip(results["documents"][0], results["metadatas"][0], results["distances"][0]):
        similaritate = 1 - dist
        if similaritate >= 0.60:
            sursa = meta.get("sursa", "Necunoscută")
            rezultate_relevante.append(f"[Sursa: {sursa} | Relevanță: {similaritate:.2f}]\n{doc}")

    return "\n---\n".join(rezultate_relevante) if rezultate_relevante else "Nu am găsit informații relevante."


def creeaza_tichet_suport(titlu: str, departament: str, urgenta: str = "Medie") -> str:
    """Creează și salvează un tichet intern de suport (IT, HR, Financiar) la cererea utilizatorului."""
    tichete = incarca_json(TICHETE_FILE)
    tichet_nou = {
        "id": f"TCK-{len(tichete) + 1:03d}",
        "data": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "titlu": titlu,
        "departament": departament,
        "urgenta": urgenta,
        "status": "Deschis",
    }
    tichete.append(tichet_nou)
    salveaza_json(TICHETE_FILE, tichete)
    return f"Tichet creat cu succes: {tichet_nou['id']} ({titlu} -> {departament}, urgență {urgenta})."


FUNCTIONS_AVAILABLE = {
    "search_in_proceeding": search_in_proceeding,
    "creeaza_tichet_suport": creeaza_tichet_suport,
}

# 7. Interfața principală pe 3 tab-uri
tab_chat, tab_bon, tab_ops = st.tabs([
    "💬 Chat RAG, Vision & Tichete",
    "🧾 Extractor Bonuri (Pydantic)",
    "📊 Registru Operațional",
])

with tab_chat:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("Întreabă din documente, analizează o poză sau cere deschiderea unui tichet..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        recently_historical = st.session_state.messages[-8:]
        context_text = "\n".join([f"{m['role']}: {m['content']}" for m in recently_historical])
        prompt_text = (
            f"Istoric recent:\n{context_text}\n\n"
            "Răspunde la ultima cerere folosind documentele (search_in_proceeding), "
            "imaginea atașată sau creând un tichet (creeaza_tichet_suport) dacă utilizatorul solicită suport."
        )

        parte_imagine = None
        if imagine_incarcata:
            parte_imagine = types.Part.from_bytes(
                data=imagine_incarcata.getvalue(),
                mime_type=imagine_incarcata.type,
            )
            continut_cerere = [parte_imagine, prompt_text]
        else:
            continut_cerere = prompt_text

        with st.chat_message("assistant"):
            with st.spinner("Procesez cererea..."):
                start_timp=time.perf_counter()
                try:
                    response=apeleaza_gemini_cu_retry(
                        contents=continut_cerere,
                        config=types.GenerateContentConfig(
                            tools=[search_in_proceeding,creeaza_tichet_suport]
                        ),
                    )
                    total_token_count=response.usage_metadata.total_token_count if response.usage_metadata else 0
                    unelte_folosite=[]
                    if response.function_calls:
                        rezultate_tools=[]
                        for call in response.function_calls:
                            unelte_folosite.append(call.name)
                            fn=FUNCTIONS_AVAILABLE.get(call.name)
                            if fn:
                                rezultate_tools.append(f"[{call.name}]: {fn(**call.args)}")
                            else:
                                rezultate_tools.append(f"[Eroare]: Funcția {call.name} nu există.")
                        rez_combinat="\n".join(rezultate_tools)
                        text_final=(
                            f"Context conversație:\n{context_text}\n\n"
                            f"Rezultatele acțiunilor executate:\n{rez_combinat}\n\n"
                            "Formulează un răspuns clar, citează fișierul sursă și pagina (dacă există) "
                            "și confirmă eventualele tichete create."
                        )
                        continut_final=[parte_imagine,text_final] if parte_imagine else text_final
                        r_final=apeleaza_gemini_cu_retry(contents=continut_final)
                        text_answer=r_final.text
                    else:
                        text_answer=response.text or "Nu am putut genera raspuns"
                    durata=time.perf_counter()-start_timp
                    detalii_log=(
                        f"Unelte: {', '.join(unelte_folosite)}" if unelte_folosite else "Răspuns direct"
                    )
                    salveaza_log("chat_rag",durata,"ok",detalii_log,tokeni=total_token_count)
                    st.markdown(text_answer)
                    st.session_state.messages.append({"role":"assistant","content":text_answer})
                except Exception as e:
                    durata=time.perf_counter()-start_timp
                    salveaza_log("chat_rag",durata,"eroare",str(e))
                    st.error(f"Eroare: {e}")

with tab_bon:
    st.subheader("Procesare Automată Bon Fiscal (Structured Output + Salvare)")
    st.caption("Încarcă poza unui bon în sidebar la 'Atașament Vizual', apoi apasă butonul de mai jos.")

    if st.button("Extrage, validează și înregistrează bonul"):
        if imagine_incarcata:
            with st.spinner("Extrag datele structurate JSON..."):
                try:
                    parte_img = types.Part.from_bytes(
                        data=imagine_incarcata.getvalue(),
                        mime_type=imagine_incarcata.type,
                    )
                    response_json = apeleaza_gemini_cu_retry(
                        contents=[parte_img, "Extrage toate datele fiscale din acest bon."],
                        config=types.GenerateContentConfig(
                            response_mime_type="application/json",
                            response_schema=DateBonFiscal,
                        ),
                    )

                    bon = DateBonFiscal.model_validate_json(response_json.text)

                    st.subheader(f"🏪 Furnizor: {bon.furnizor}")
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Total Bon", f"{bon.suma_totala} {bon.moneda}")
                    c2.metric("Data", bon.data_bon)
                    c3.metric("Alcool detectat", "Da ❌" if bon.contine_alcool else "Nu ✅")
                    st.write("**Produse:**", ", ".join(bon.produse))

                    if bon.contine_alcool:
                        status = "Respins (Alcool)"
                        suma_aprobata = 0.0
                        st.error("Respins automat: Bonul conține băuturi alcoolice.")
                    elif bon.suma_totala > 75:
                        status = "Aprobat Parțial (Plafon 75)"
                        suma_aprobata = 75.0
                        st.warning(f"Aprobat parțial: Se decontează plafonul de 75 {bon.moneda} (din {bon.suma_totala}).")
                    else:
                        status = "Aprobat Integral"
                        suma_aprobata = bon.suma_totala
                        st.success(f"Aprobat integral: {bon.suma_totala} {bon.moneda}")

                    deconturi = incarca_json(DECONTURI_FILE)
                    inregistrare = bon.model_dump()
                    inregistrare["status_decont"] = status
                    inregistrare["suma_aprobata"] = suma_aprobata
                    inregistrare["procesat_la"] = datetime.now().strftime("%Y-%m-%d %H:%M")
                    deconturi.append(inregistrare)
                    salveaza_json(DECONTURI_FILE, deconturi)

                    with st.expander("Vezi JSON-ul validat"):
                        st.json(inregistrare)
                except Exception as e:
                    st.error(f"Eroare la procesare: {e}")
        else:
            st.warning("Încarcă mai întâi o imagine în sidebar!")

with tab_ops:
    col_t, col_d = st.columns(2)
    with col_t:
        st.subheader("🎫 Tichete de Suport Create")
        tichete_salvate = incarca_json(TICHETE_FILE)
        if tichete_salvate:
            st.dataframe(tichete_salvate, use_container_width=True)
        else:
            st.info("Niciun tichet creat încă. Cere în chat deschiderea unui tichet!")

    with col_d:
        st.subheader("💳 Registru Deconturi Procesate")
        deconturi_salvate = incarca_json(DECONTURI_FILE)
        if deconturi_salvate:
            st.dataframe(deconturi_salvate, use_container_width=True)
        else:
            st.info("Niciun bon procesat încă. Folosește tab-ul 'Extractor Bonuri'!")

    st.divider()
    st.subheader("Monitorizare si Loguri Ai")
    loguri_salvate=citeste_loguri()
    if loguri_salvate:
        m1,m2,m3,m4=st.columns(4)
        m1.metric("Total cereri AI",len(loguri_salvate))
        m2.metric("Latenta medie",f"{citeste_medie_latenta()} s")
        erori=sum(1 for l in loguri_salvate if l.get("status")=="eroare")
        m3.metric("Erori",erori)
        total_tokeni=sum(int(l.get("tokeni",0)) for l in loguri_salvate)
        m4.metric("Total tokeni consumati:",total_tokeni)
        st.dataframe(list(reversed(loguri_salvate)),use_container_width=True)
    else:
        st.info("Niciun log inregistrat")