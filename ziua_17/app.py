import json
import os
import time
from pathlib import Path

import chromadb
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from pypdf import PdfReader

env_local = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=env_local, override=True)
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY", "").strip()
if not api_key:
    st.error("Key not found")
    st.stop()

client = genai.Client(api_key=api_key)

cale_db = str(Path(__file__).resolve().parent / "vectorial_base")
chroma_client = chromadb.PersistentClient(path=cale_db)
collection = chroma_client.get_or_create_collection(
    name="company_document",
    metadata={"hnsw:space": "cosine"},
)

st.set_page_config(page_title="Marian AI", page_icon="🤖")
st.title("🤖 Assistant AI — RAG & Structured Outputs")


# 1. Schema Pydantic pentru extracție garantată JSON
class DateBonFiscal(BaseModel):
    furnizor: str = Field(description="Numele comerciantului de pe bon")
    data_bon: str = Field(description="Data emisă pe bon (YYYY-MM-DD) sau Necunoscută")
    produse: list[str] = Field(description="Lista produselor de pe bon")
    suma_totala: float = Field(description="Suma totală de plată")
    moneda: str = Field(description="Moneda bonului (ex: RON, EUR)")
    contine_alcool: bool = Field(description="True dacă există băuturi alcoolice pe bon, altfel False")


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


def extract_text_pdf(uploader_file) -> str:
    reader = PdfReader(uploader_file)
    text_complet = []
    for nr_page, page in enumerate(reader.pages, start=1):
        text_page = page.extract_text() or ""
        text_complet.append(f"[Pagina {nr_page}]\n{text_page}")
    return "\n".join(text_complet)


if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Documente")
    upload_files = st.file_uploader(
        "Incarca",
        accept_multiple_files=True,
        type=["pdf", "txt", "md"],
    )
    if st.button("Index in chromadb"):
        if upload_files:
            with st.spinner("Se indexeaza baza..."):
                for f in upload_files:
                    if f.name.endswith(".pdf"):
                        content = extract_text_pdf(f)
                    else:
                        content = f.getvalue().decode("utf-8")
                    scraps = upload_and_share(content)
                    for idx, frag in enumerate(scraps):
                        vec = obtain_vector(frag)
                        collection.upsert(
                            ids=[f"{f.name}_chunk_{idx}"],
                            documents=[frag],
                            embeddings=[vec],
                            metadatas=[{"sursa": f.name}],
                        )
            st.success("Documente indexate")
            st.rerun()
        else:
            st.warning("Incarca cel putin un fisier")

    st.divider()
    date_db = collection.get(include=["metadatas"])
    fisiere_salvate = sorted(
        {meta["sursa"] for meta in date_db["metadatas"] if meta and "sursa" in meta}
    )

    st.header("Filtru cautare")
    optiuni_cautare = ["Toate documentele"] + fisiere_salvate
    fisier_selectat = st.selectbox("Cauta doar in", optiuni_cautare)

    st.header("Administrare DB")
    if fisiere_salvate:
        fisier_de_sters = st.selectbox("Selecteaza doc de sters", fisiere_salvate)
        if st.button("Sterge document"):
            collection.delete(where={"sursa": fisier_de_sters})
            st.success(f"Documentul {fisier_de_sters} a fost sters")
            st.rerun()
    else:
        st.caption("Niciun doc indexat momentan")

    st.divider()
    st.metric("Fragmente in DB", collection.count())
    st.metric("Mesaje in sesiune", len(st.session_state.messages))

    st.divider()
    st.header("Analiza vizuala")
    imagine_incarcata = st.file_uploader(
        "Ataseaza o imagine",
        type=["png", "jpg", "jpeg", "webp"],
        key="vision_uploader",
    )
    if imagine_incarcata:
        st.image(imagine_incarcata, caption="Imagine atasata", use_container_width=True)

    st.divider()
    if st.button("Reseteaza chat"):
        st.session_state.messages = []
        st.rerun()
    if st.session_state.messages:
        json_data = json.dumps(st.session_state.messages, indent=2, ensure_ascii=False)
        st.download_button(
            label="Descarca",
            data=json_data,
            file_name="historical.json",
            mime="application/json",
        )


def search_in_proceeding(question: str) -> str:
    """Cauta informatii relevante in baza de date vectoriala."""
    if collection.count() == 0:
        return "Baza de date goala"
    vec_question = obtain_vector(question)
    if fisier_selectat != "Toate documentele":
        results = collection.query(
            query_embeddings=[vec_question],
            n_results=3,
            where={"sursa": fisier_selectat},
        )
    else:
        results = collection.query(
            query_embeddings=[vec_question],
            n_results=3,
        )

    documente = results["documents"][0]
    metadate = results["metadatas"][0]
    distance = results["distances"][0]

    rezultate_relevante = []
    for doc, meta, dist in zip(documente, metadate, distance):
        similaritate = 1 - dist
        if similaritate >= 0.60:
            sursa = meta.get("sursa", "Necunoscuta")
            rezultate_relevante.append(
                f"Sursa: {sursa} | Relevanta: {similaritate:.2f}\n{doc}"
            )
    if rezultate_relevante:
        return "\n----\n".join(rezultate_relevante)
    return "Nu am gasit informatii"


FUNCTIONS_AVAILABLE = {
    "search_in_proceeding": search_in_proceeding,
}

# Împărțim interfața în 2 tab-uri clare: Chat RAG și Extractor Structurat
tab_chat, tab_bon = st.tabs(["💬 Chat RAG & Vision", "🧾 Extractor Bonuri (JSON)"])

with tab_chat:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("Intrebare..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        recently_historical = st.session_state.messages[-8:]
        context_text = "\n".join([f"{m['role']}: {m['content']}" for m in recently_historical])
        prompt_text = (
            f"Istoric recent:\n{context_text}\n\n"
            "Raspunde la ultima cerere folosind baza de date si/sau imaginea atasata."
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
            with st.spinner("Analizez..."):
                try:
                    response = apeleaza_gemini_cu_retry(
                        contents=continut_cerere,
                        config=types.GenerateContentConfig(
                            tools=[search_in_proceeding]
                        ),
                    )
                    text_answer = ""
                    if response.function_calls:
                        for call in response.function_calls:
                            name = call.name
                            args = call.args
                            if name in FUNCTIONS_AVAILABLE:
                                rez = FUNCTIONS_AVAILABLE[name](**args)
                                text_final = (
                                    f"Context conversație:\n{context_text}\n\n"
                                    f"Rezultatul căutării:\n{rez}\n\n"
                                    "Formulează un răspuns clar (comparând și cu imaginea dacă este atașată) "
                                    "și menționează întotdeauna fișierul sursă și pagina (dacă apare)."
                                )
                                continut_final = [parte_imagine, text_final] if parte_imagine else text_final
                                r_final = apeleaza_gemini_cu_retry(contents=continut_final)
                                text_answer = r_final.text
                            else:
                                text_answer = f"Eroare: functia {name} nu exista"
                    else:
                        text_answer = response.text if response.text else "Nu am putut genera raspuns"

                    st.markdown(text_answer)
                    st.session_state.messages.append({"role": "assistant", "content": text_answer})
                except Exception as e:
                    st.error(f"Eroare: {e}")

with tab_bon:
    st.subheader("Procesare Automată Bon Fiscal (Structured Output)")
    st.caption("Încarcă o imagine în sidebar la 'Analiza vizuala', apoi apasă butonul de mai jos.")

    if st.button("Extrage și validează bonul"):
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
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Total Bon", f"{bon.suma_totala} {bon.moneda}")
                    col2.metric("Data", bon.data_bon)
                    col3.metric("Alcool detectat", "Da ❌" if bon.contine_alcool else "Nu ✅")

                    st.write("**Produse:**", ", ".join(bon.produse))

                    if bon.contine_alcool:
                        st.error("Respins automat: Bonul conține băuturi alcoolice.")
                    elif bon.suma_totala > 75:
                        st.warning(f"Aprobat parțial: Plafon maxim 75 {bon.moneda} (din {bon.suma_totala}).")
                    else:
                        st.success(f"Aprobat integral: {bon.suma_totala} {bon.moneda}")

                    with st.expander("Vezi JSON-ul brut returnat de Gemini"):
                        st.json(bon.model_dump())

                except Exception as e:
                    st.error(f"Eroare la procesare: {e}")
        else:
            st.warning("Încarcă mai întâi o imagine în sidebar la 'Analiza vizuala'!")