import os
import json
from pathlib import Path
import chromadb
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pypdf import PdfReader

# 1. Configurare mediu & client Gemini
env_local = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=env_local, override=True)
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY", "").strip()
if not api_key:
    st.error("Nu s-a găsit GEMINI_API_KEY în fișierul .env")
    st.stop()

client = genai.Client(api_key=api_key)

# 2. Inițializare bază de date vectorială persistentă (ChromaDB)
cale_db = str(Path(__file__).resolve().parent / "vectorial_base")
chroma_client = chromadb.PersistentClient(path=cale_db)
colection = chroma_client.get_or_create_collection(
    name="company_document",
    metadata={"hnsw:space": "cosine"},
)

st.set_page_config(page_title="ChromaDB RAG", page_icon="🧠")
st.title("🧠 Asistent AI cu Memorie Persistentă")


# 3. Funcții de procesare text, PDF și embeddings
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


def extract_text_pdf(uploaded_file) -> str:
    reader = PdfReader(uploaded_file)
    text_complet = []
    for nr_page, page in enumerate(reader.pages, start=1):
        text_page = page.extract_text() or ""
        text_complet.append(f"[Pagina {nr_page}]\n{text_page}")
    return "\n".join(text_complet)


# 4. Inițializare sesiune & Sidebar (Upload + Indexare pe disk)
if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("📂 Documente")
    uploaded_files = st.file_uploader(
        "Încarcă fișiere (.pdf, .txt, .md)",
        accept_multiple_files=True,
        type=["txt", "md", "pdf"],
    )

    if st.button("Index in ChromaDB"):
        if uploaded_files:
            with st.spinner("Se indexează în baza de date..."):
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
            st.success("Documente indexate cu succes pe disk!")
        else:
            st.warning("Încarcă cel puțin un fișier!")

    st.divider()
    st.metric("Fragmente în DB", colection.count())
    st.metric("Mesaje în sesiune", len(st.session_state.messages))

    if st.button("Resetează chat"):
        st.session_state.messages = []
        st.rerun()

    if st.session_state.messages:
        json_data = json.dumps(st.session_state.messages, indent=2, ensure_ascii=False)
        st.download_button(
            label="Descarcă istoric JSON",
            data=json_data,
            file_name="historical.json",
            mime="application/json",
        )


# 5. Tool-ul de căutare în ChromaDB
def search_in_proceeding(question: str) -> str:
    """Caută informații relevante în baza de date vectorială a documentelor."""
    if colection.count() == 0:
        return "Baza de date este goală. Te rog încarcă și indexează cel puțin un document."

    vec_question = obtain_vector(question)
    results = colection.query(
        query_embeddings=[vec_question],
        n_results=3,
    )

    documente = results["documents"][0]
    metadate = results["metadatas"][0]
    distante = results["distances"][0]

    rezultate_relevante = []
    for doc, meta, dist in zip(documente, metadate, distante):
        similaritate = 1 - dist
        if similaritate >= 0.60:
            sursa = meta.get("sursa", "Necunoscută")
            rezultate_relevante.append(
                f"[Sursa: {sursa} | Relevanță: {similaritate:.2f}]\n{doc}"
            )

    if rezultate_relevante:
        return "\n---\n".join(rezultate_relevante)
    return "Nu am găsit informații relevante în documentele indexate."


FUNCTIONS_AVAILABLE = {
    "search_in_proceeding": search_in_proceeding,
}

# 6. Afișarea istoricului și bucla de chat
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Pune o întrebare din documentele indexate..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    recently_historical = st.session_state.messages[-6:]
    context_text = "\n".join([f"{m['role']}: {m['content']}" for m in recently_historical])

    with st.chat_message("assistant"):
        with st.spinner("Caut în baza de date..."):
            try:
                response = client.models.generate_content(
                    model="gemini-3.8-flash",
                    contents=f"Istoric recent:\n{context_text}\n\nRăspunde la ultima cerere folosind baza de date de documente.",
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
                            r_final = client.models.generate_content(
                                model="gemini-3.8-flash",
                                contents=(
                                    f"Context conversație:\n{context_text}\n\n"
                                    f"Rezultatul căutării:\n{rez}\n\n"
                                    "Formulează un răspuns clar și menționează întotdeauna fișierul sursă și pagina (dacă apare)."
                                ),
                            )
                            text_answer = r_final.text
                        else:
                            text_answer = f"Eroare: funcția {name} nu există."
                else:
                    text_answer = response.text if response.text else "Nu am putut genera un răspuns."

                st.markdown(text_answer)
                st.session_state.messages.append({"role": "assistant", "content": text_answer})

            except Exception as e:
                st.error(f"Eroare: {e}")