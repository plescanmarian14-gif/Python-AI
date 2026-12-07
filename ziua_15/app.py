import json
import os
import time
from pathlib import Path

import chromadb
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pypdf import PdfReader

env_local = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=env_local, override=True)
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY", "").strip()
if not api_key:
    st.error("Not found key")
    st.stop()

client = genai.Client(api_key=api_key)

cale_db = str(Path(__file__).resolve().parent / "vectorial_base")
chroma_client = chromadb.PersistentClient(path=cale_db)
colection = chroma_client.get_or_create_collection(
    name="company_document",
    metadata={"hnsw:space": "cosine"},
)

st.set_page_config(page_title="Application", page_icon="🗂️")
st.title("Assistent")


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
                model="gemini-2.5-flash",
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
    uploaded_files = st.file_uploader(
        "Incarca fisiere",
        accept_multiple_files=True,
        type=["txt", "md", "pdf"],
    )
    if st.button("Index in ChromaDB"):
        if uploaded_files:
            with st.spinner("Se indexeaza baza de date..."):
                for f in uploaded_files:
                    if f.name.endswith(".pdf"):
                        content = extract_text_pdf(f)
                    else:
                        content = f.getvalue().decode("utf-8")
                    scraps = upload_and_share(content)
                    for idx, frag in enumerate(scraps):
                        vec = obtain_vector(frag)
                        colection.upsert(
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
    date_db = colection.get(include=["metadatas"])
    fisiere_salvate = sorted(
        {meta["sursa"] for meta in date_db["metadatas"] if meta and "sursa" in meta}
    )

    st.header("Filtru Cautare")
    optiuni_cautare = ["Toate documentele"] + fisiere_salvate
    fisier_selectat = st.selectbox("Cauta doar in:", optiuni_cautare)

    st.header("Administrare DB")
    if fisiere_salvate:
        fisier_de_sters = st.selectbox("Selecteaza doc de sters", fisiere_salvate)
        if st.button("Sterge document selectat"):
            colection.delete(where={"sursa": fisier_de_sters})
            st.success(f"Documentul '{fisier_de_sters}' a fost sters")
            st.rerun()
    else:
        st.caption("Niciun document indexat momentan")

    st.divider()
    st.metric("Fragmente in DB", colection.count())
    st.metric("Mesaje in sesiune", len(st.session_state.messages))

    if st.button("Reseteaza chat"):
        st.session_state.messages = []
        st.rerun()

    if st.session_state.messages:
        json_data = json.dumps(st.session_state.messages, indent=2, ensure_ascii=False)
        st.download_button(
            label="Descarca istoric",
            data=json_data,
            file_name="historical.json",
            mime="application/json",
        )


def search_in_proceeding(question: str) -> str:
    """Cauta informatii relevante in baza de date vectoriala."""
    if colection.count() == 0:
        return "Baza este goala"

    vec_question = obtain_vector(question)
    if fisier_selectat != "Toate documentele":
        results = colection.query(
            query_embeddings=[vec_question],
            n_results=3,
            where={"sursa": fisier_selectat},
        )
    else:
        results = colection.query(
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
                f"[Sursa: {sursa} | Relevanta: {similaritate:.2f}]\n{doc}"
            )
    if rezultate_relevante:
        return "\n---\n".join(rezultate_relevante)
    return "Nu am gasit informatii"


FUNCTIONS_AVAILABLE = {
    "search_in_proceeding": search_in_proceeding,
}

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Pune intrebare..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    recently_historical = st.session_state.messages[-6:]
    context_text = "\n".join([f"{m['role']}: {m['content']}" for m in recently_historical])

    with st.chat_message("assistant"):
        with st.spinner("Cauta in baza de date..."):
            try:
                response = apeleaza_gemini_cu_retry(
                    contents=f"Istoric recent:\n{context_text}\n\nRaspunde la ultima cerere folosind baza de date.",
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
                            r_final = apeleaza_gemini_cu_retry(
                                contents=(
                                    f"Context conversație:\n{context_text}\n\n"
                                    f"Rezultatul căutării:\n{rez}\n\n"
                                    "Formulează un răspuns clar și menționează întotdeauna fișierul sursă și pagina (dacă apare)."
                                ),
                            )
                            text_answer = r_final.text
                        else:
                            text_answer = f"Eroare: functia {name} nu exista"
                else:
                    text_answer = response.text if response.text else "Nu am putut genera raspuns"

                st.markdown(text_answer)
                st.session_state.messages.append({"role": "assistant", "content": text_answer})
            except Exception as e:
                st.error(f"Eroare: {e}")