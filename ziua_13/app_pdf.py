import os
import math
import json
from pathlib import Path
from google import genai
from dotenv import load_dotenv
from google.genai import types
import streamlit as st
from pypdf import PdfReader

env_local=Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=env_local,override=True)
load_dotenv()

api_key=os.getenv("GEMINI_API_KEY").strip()
if not api_key:
    st.error("Key not found")
    st.stop()

client=genai.Client(api_key=api_key)

st.set_page_config(page_title="PDF.app")
st.title("Assistant AI for pdf")

def upload_and_share(text:str,size:int=500,overleap:int=80)->list[str]:
    pieces=[]
    for i in range(0,len(text),size-overleap):
        pieces.append(text[i:i+size])
    return pieces

def obtain_vector(text:str)->list[float]:
    answer=client.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
    )
    return answer.embeddings[0].values
def cos(v1:list[float],v2:list[float])->float:
    scalar_product=sum(a*b for a,b in zip(v1,v2))
    norma_v1=math.sqrt(sum(a*a for a in v1))
    norma_v2=math.sqrt(sum(b*b for b in v2))
    if norma_v1==0 or norma_v2==0:
        return 0.0
    return scalar_product/(norma_v2*norma_v1)

@st.cache_data
def index_file(texts_file:list[tuple[str,str]])->list[tuple[str,str,list[float]]]:
    index=[]
    for name_file,text in texts_file:
        scraps=upload_and_share(text)
        for scrap in scraps:
            vec=obtain_vector(scrap)
            index.append((name_file,scrap,vec))
    return index

def extract_text_pdf(file_uploader)->str:
    reader=PdfReader(file_uploader)
    text_complet=[]
    for nr_page,page in enumerate(reader.pages,start=1):
        text_page=page.extract_text() or ""
        text_complet.append(f"[Pagina {nr_page}]\n{text_page}")
    return "\n".join(text_complet)

if "messages" not in st.session_state:
    st.session_state.messages=[]
with st.sidebar:
    st.header("Document")
    file_uploader=st.file_uploader(
        "upload file",
        accept_multiple_files=True,
        type=["txt","md","pdf"]
    )
    if not file_uploader:
        st.info("upload file please!")
        st.stop()
    data_file=[]
    for f in file_uploader:
        if f.name.endswith("pdf"):
            content=extract_text_pdf(f)
        else:
            content=f.getvalue().decode("utf-8")
        data_file.append((f.name,content))
    indexed_base=index_file(data_file)
    st.success(f"{len(data_file)} fisiere ({len(indexed_base)} fragmente")
    st.divider()
    st.metric("messages in session",len(st.session_state.messages))
    if st.session_state.messages:
        json_data=json.dumps(st.session_state.messages,indent=2,ensure_ascii=False)
        st.download_button(
            label="Download",
            data=json_data,
            file_name="historical.json",
            mime="application/json"
        )

def record_ticket(name_client:str,subject:str,details:str)->str:
    path_json=Path(__file__).resolve().parent/ "text.txt"
    if path_json.exists():
        tickets=json.loads(path_json.read_text(encoding="utf-8"))
    else:
        tickets=[]
    tickets.append(
        {
            "client":name_client,
            "subject":subject,
            "details":details,
            "status":"open"
        }
    )
    path_json.write_text(json.dumps(tickets,indent=2,ensure_ascii=False),encoding="utf-8")
    return f"Ticket record with succes for {name_client} on subject '{subject}'"

def search_in_proceeding(question:str)->str:
    """search information in download document"""
    vec_question=obtain_vector(question)
    scores=[]
    for name_file,scrap,vec_scrap in indexed_base:
        score=cos(vec_question,vec_scrap)
        if score>=0.60:
            scores.append((vec_question,vec_scrap))
    scores.sort(key=lambda x:x[0],reverse=True)
    top_3=[]
    for scor,name_file,scrap in scores[:3]:
        top_3.append((f"[Sursa:{name_file}| Relevanta:{scor:.2f}]\n{scrap}"))
    if top_3:
        return "\n--\n".join(top_3)
    return "Not found"

def schedule_vacation(name_employee:str,data_start:str,number_days:int)->str:
    path=Path(__file__).resolve().parent / "regulamente.txt"
    if path.exists():
        schedule=json.load(path.read_text(encoding="utf-8"))
    else:
        schedule=[]
    schedule.append(
        {
            "name_employee":name_employee,
            "data_start":data_start,
            "number_zile":number_days
        }
    )
    path.write_text(json.dumps(schedule,indent=2,ensure_ascii=False),encoding="utf-8")
    return f"Employee {name_employee} will receive {number_days} days of schedule start with date {data_start}"

FUNCTIONS_AVAILABLE={
    "schedule_vacation":schedule_vacation,
    "record_ticket":record_ticket,
    "search_in_proceeding":search_in_proceeding,
}

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("O intrebare..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    recently_historical = st.session_state.messages[-6:]
    context_text = "\n".join([f"{m['role']}: {m['content']}" for m in recently_historical])

    with st.chat_message("assistant"):
        with st.spinner("Caut in documente..."):
            try:
                response = client.models.generate_content(
                    model="gemini-3.8-flash",
                    contents=f"Istoric recent:\n{context_text}\n\nRăspunde la ultima cerere folosind documentele.",
                    config=types.GenerateContentConfig(
                        tools=[search_in_proceeding, record_ticket, schedule_vacation]
                    ),
                )

                text_answer = ""
                if response.function_calls:
                    rezultate_tools = []
                    for call in response.function_calls:
                        name = call.name
                        args = call.args
                        if name in FUNCTIONS_AVAILABLE:
                            rez = FUNCTIONS_AVAILABLE[name](**args)
                            rezultate_tools.append(rez)
                        else:
                            rezultate_tools.append(f"Eroare: functia {name} nu exista.")

                    rezultat_combinat = "\n---\n".join(rezultate_tools)
                    r_final = client.models.generate_content(
                        model="gemini-3.8-flash",
                        contents=(
                            f"Context conversație:\n{context_text}\n\n"
                            f"Rezultatele obținute:\n{rezultat_combinat}\n\n"
                            "Formulează un răspuns clar și menționează întotdeauna numele fișierului sursă și pagina (dacă există)."
                        ),
                    )
                    text_answer = r_final.text
                else:
                    text_answer = response.text if response.text else "Nu am putut genera un răspuns."

                st.markdown(text_answer)
                st.session_state.messages.append({"role": "assistant", "content": text_answer})

            except Exception as e:
                st.error(f"Eroare: {e}")