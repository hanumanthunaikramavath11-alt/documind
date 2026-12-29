"""Streamlit local document workspace, backed exclusively by the FastAPI API."""
import html
import os

import httpx
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

API = os.getenv("DOCUMIND_API_URL", "http://127.0.0.1:8000").rstrip("/")
TIMEOUT = float(os.getenv("DOCUMIND_UI_TIMEOUT", "300"))
st.set_page_config(page_title="DocuMind | Research workspace", page_icon="📚",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
[data-testid="stAppViewContainer"] {background:#f7f8fc;}
[data-testid="stHeader"] {background:rgba(247,248,252,.95);}
[data-testid="stSidebar"] {background:#eef1f8;}
[data-testid="stSidebar"] .stMarkdown h1 {font-size:1.4rem;}
.block-container {max-width:1200px;padding-top:2.5rem;}
.hero {background:linear-gradient(120deg,#17284c,#303e78);color:white;padding:1.7rem 2rem;
border-radius:18px;margin-bottom:1.1rem;}
.hero h1 {font-size:2.35rem;margin:0;letter-spacing:-.05em;color:white;}
.hero p {margin:.45rem 0 0;color:#d9e2ff;font-size:1.02rem;}
.passage {background:#fff;border:1px solid #dce1ef;border-radius:10px;padding:14px;
white-space:pre-wrap;overflow-wrap:anywhere;color:#18233b;font:14px/1.65 system-ui;}
.passage mark {background:#ffe6a0;color:#2d2304;border-radius:3px;padding:1px;}
.source-label {font:600 12px system-ui;color:#4354a3;}
div[data-testid="stMetric"] {background:white;border:1px solid #e0e5f2;border-radius:12px;padding:12px;}
</style>
""", unsafe_allow_html=True)


def request(method: str, path: str, **kwargs):
    try:
        with httpx.Client(timeout=TIMEOUT, trust_env=False) as client:
            response = client.request(method, API + path, **kwargs)
            response.raise_for_status()
            return response
    except httpx.HTTPStatusError as exc:
        try:
            detail = exc.response.json().get("detail", exc.response.text)
        except ValueError:
            detail = exc.response.text
        st.error(str(detail))
    except httpx.RequestError:
        st.error("Cannot connect to DocuMind backend. Start FastAPI first.")
    return None


def json_request(method, path, **kwargs):
    response = request(method, path, **kwargs)
    return response.json() if response is not None else None


def citation_view(citation, key):
    st.caption(f"{citation['document_name']} · page {citation['page']}")
    passage = citation["passage"]
    start, end = citation["start"], citation["end"]
    highlighted = html.escape(passage[:start]) + "<mark>" + html.escape(passage[start:end]) + "</mark>" + html.escape(passage[end:])
    st.markdown(f'<div class="passage">{highlighted}</div>', unsafe_allow_html=True)
    if st.button("View PDF page", key=f"view-{key}"):
        reply = request("GET", f"/documents/{citation['document_id']}/pages/{citation['page']}/image",
                        params={"quote": citation["quote"][:2000]})
        if reply is not None:
            st.image(reply.content, caption="Physical PDF page (literal matches highlighted where possible)",
                     use_container_width=True)


def render_result(result, key):
    if result["refused"]:
        st.warning(result["answer"])
    else:
        st.markdown(result["answer"])
    st.caption(f"{result['profile']} · {result['mode']} retrieval · {result['latency_ms'] / 1000:.2f} s")
    if result["resolved_question"] != result["question"]:
        with st.expander("Follow-up query context"):
            st.text(result["resolved_question"])
    for index, claim in enumerate(result["claims"]):
        with st.expander(f"Evidence {index+1} · {claim['reason']}", expanded=index == 0):
            for j, citation in enumerate(claim["citations"]):
                citation_view(citation, f"{key}-{index}-{j}")
    if result["rejected_claims"]:
        with st.expander(f"Unsupported claims withheld ({len(result['rejected_claims'])})"):
            for claim in result["rejected_claims"]:
                st.write(claim["text"])
                st.caption(claim["reason"])
    if result.get("generation_trace"):
        with st.expander("Question answerability checks"):
            for step in result["generation_trace"]:
                st.markdown(f"**{step['stage'].replace('_', ' ').title()}** · {step['decision']}")
                if "rejected" in step:
                    st.caption(f"Candidate units retained: {step.get('kept', 0)}")
                    if step["rejected"]:
                        st.write(step["rejected"])
                if "source" in step:
                    st.caption(f"{step['source']} · page {step['page']}")
                if "quote" in step:
                    st.text(step["quote"])
                if "span" in step:
                    st.caption(f"Extracted answer span: {step['span']}")
    if result["retrieved"]:
        with st.expander("Retrieval trace"):
            st.dataframe([{"Document": h["chunk"]["document_name"], "Page": h["chunk"]["page"],
                           "Cosine": round(h["semantic"], 3), "BM25": round(h["bm25"], 3),
                           "Relevance": round(h["relevance"], 3)} for h in result["retrieved"]],
                         hide_index=True, use_container_width=True)


if "messages" not in st.session_state:
    st.session_state.messages = []
st.markdown('<div class="hero"><h1>DocuMind</h1><p>Ask your documents. Inspect the evidence. Trust the citations, not just the answer.</p></div>',
            unsafe_allow_html=True)

health = json_request("GET", "/health")
if health is None:
    st.stop()
docs = json_request("GET", "/documents") or []
with st.sidebar:
    st.title("Document library")
    st.caption(f"Backend online · {health['profile']} profile")
    uploads = st.file_uploader("Upload PDF documents", type=["pdf"], accept_multiple_files=True)
    if st.button("Index documents", disabled=not uploads, type="primary", use_container_width=True):
        with st.spinner("Extracting text and creating embeddings…"):
            response = json_request("POST", "/documents", files=[
                ("files", (file.name, file.getvalue(), "application/pdf")) for file in uploads])
            if response:
                st.session_state.upload_feedback = response["results"]
                st.rerun()
    for item in st.session_state.pop("upload_feedback", []):
        if item["status"] == "error":
            st.error(f"{item['name']}: {item['error']}")
        else:
            st.success(f"{item['name']}: {item['status']}")
    names = {doc["id"]: doc["name"] for doc in docs}
    selected = st.multiselect("Documents in scope", list(names), default=list(names),
                              format_func=lambda i: names[i])
    with st.expander("Manage indexed documents"):
        for doc in docs:
            st.write(doc["name"])
            st.caption(f"{doc['pages']} pages · {doc['chunks']} chunks")
            for warning in doc["warnings"]:
                st.caption(warning)
            if st.button("Remove", key=f"delete-{doc['id']}"):
                if json_request("DELETE", f"/documents/{doc['id']}") is not None:
                    st.session_state.messages = []
                    st.rerun()
    st.divider()
    mode = st.radio("Retrieval method", ["hybrid", "semantic"],
                    format_func=lambda v: "Hybrid + reranking" if v == "hybrid" else "Semantic only")
    compare = st.toggle("Compare selected documents", value=False)
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    st.caption("PDFs, vectors, and conversation processing remain on the configured local backend. Use trusted documents.")

cols = st.columns(3)
cols[0].metric("Documents", health["documents"])
cols[1].metric("Indexed passages", health["chunks"])
cols[2].metric("In scope", len(selected))
if health["profile"] == "offline":
    st.info("Offline mode: deterministic feature hashing and extractive answers. Neural models and Ollama are not used.")
question_tab, verify_tab = st.tabs(["Ask documents", "Verify a claim"])
with question_tab:
    if not docs:
        st.info("Upload and index one or more PDFs in the sidebar to start.")
    if compare and not 2 <= len(selected) <= 8:
        st.warning("Select 2–8 documents for comparison.")
    for i, message in enumerate(st.session_state.messages):
        with st.chat_message("user"):
            st.write(message["question"])
        with st.chat_message("assistant"):
            render_result(message["result"], f"chat-{i}")
    q = st.chat_input("Ask a question about the selected PDFs…",
                      disabled=not selected or (compare and not 2 <= len(selected) <= 8))
    if q:
        with st.spinner("Retrieving and checking evidence…"):
            result = json_request("POST", "/ask", json={"question": q, "document_ids": selected,
                "history": [m["question"] for m in st.session_state.messages[-5:]], "compare": compare, "mode": mode})
        if result:
            st.session_state.messages.append({"question": q, "result": result})
            st.rerun()
with verify_tab:
    st.subheader("Check a factual claim against the indexed documents")
    st.caption("Unsupported means evidence was insufficient; it does not establish that the claim is false.")
    with st.form("verify"):
        claim = st.text_area("Claim to verify", placeholder="The battery capacity is 4500 mAh.")
        submitted = st.form_submit_button("Verify evidence", disabled=not selected)
    if submitted and claim.strip():
        with st.spinner("Checking the claim…"):
            result = json_request("POST", "/verify", json={"claim": claim, "document_ids": selected})
        if result:
            st.session_state.verification = result
    if "verification" in st.session_state:
        result = st.session_state.verification
        if result["status"] == "supported":
            st.success("Supported by retrieved evidence")
        else:
            st.warning("Unsupported by retrieved evidence")
        st.write(result["text"])
        st.caption(result["reason"])
        for i, citation in enumerate(result["citations"]):
            citation_view(citation, f"verified-{i}")
