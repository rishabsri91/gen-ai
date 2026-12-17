"""
Streamlit chat UI — same frontend/backend split as ../RAG-Chatbot/streamlit.py,
adapted for a fixed product catalog (no upload tab) and a product-results
panel so the retrieval is visibly grounded, not just a black-box answer.
"""
import requests
import streamlit as st

API_URL = "http://localhost:8000"

st.set_page_config(page_title="Shopping Bot", page_icon="🛍️", layout="wide")

with st.sidebar:
    st.header("System Status")
    if st.button("Check Backend Status"):
        try:
            r = requests.get(f"{API_URL}/", timeout=2)
            st.success(f"✅ Online — {r.json().get('catalog_size', '?')} products indexed")
        except Exception:
            st.error("❌ Cannot connect to backend")
            st.info("Run `uvicorn main:app --reload` first.")

    if st.button("Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

    st.header("Pipeline")
    st.markdown("""
    - **rewrite** follow-ups into standalone queries
    - **M1** richer product-card embeddings
    - **M2** query expansion + decomposition
    - **M3** attribute extraction → filters
    - **M4** hybrid BM25 + dense search (RRF)
    - **M6** grounded generation + dedup

    Vector store: **ChromaDB** (local, `./chroma_db`)
    """)

if "messages" not in st.session_state:
    st.session_state.messages = []

st.title("🛍️ Shopping Bot")
st.caption("Ask about products in natural language — try a vague ask "
           "(\"what should I wear to a wedding\"), an exact style code, "
           "or multiple items in one message.")

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        if m.get("rewritten_query"):
            st.caption(f"🔎 Interpreted as: _{m['rewritten_query']}_")
        st.markdown(m["content"])
        if m.get("products"):
            with st.expander(f"Retrieved products ({len(m['products'])})"):
                for p in m["products"]:
                    variant_note = f"  _(also: {', '.join(p['variants'])})_" if p.get("variants") else ""
                    st.markdown(
                        f"**{p['sku_id']}** — {p['title']} — ${p['price']:.2f}"
                        f"  \n{p['subcategory']} · {p['attrs']}{variant_note}"
                    )

if prompt := st.chat_input("Ask about a product..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        placeholder.markdown("Thinking...")
        try:
            payload = {
                "messages": [
                    {"role": m["role"], "content": m["content"]}
                    for m in st.session_state.messages
                ]
            }
            resp = requests.post(f"{API_URL}/chat", json=payload, timeout=60)
            if resp.status_code == 200:
                data = resp.json()
                answer_text = data["answer"]
                products = data["products"]
                rewritten_query = data.get("rewritten_query")
            else:
                answer_text = f"Error: {resp.text}"
                products = []
                rewritten_query = None
        except requests.exceptions.ConnectionError:
            answer_text = "Cannot connect to the backend. Run `uvicorn main:app --reload` first."
            products = []
            rewritten_query = None
        except Exception as e:
            answer_text = f"An error occurred: {e}"
            products = []
            rewritten_query = None

        if rewritten_query:
            st.caption(f"🔎 Interpreted as: _{rewritten_query}_")
        placeholder.markdown(answer_text)
        if products:
            with st.expander(f"Retrieved products ({len(products)})"):
                for p in products:
                    variant_note = f"  _(also: {', '.join(p['variants'])})_" if p.get("variants") else ""
                    st.markdown(
                        f"**{p['sku_id']}** — {p['title']} — ${p['price']:.2f}"
                        f"  \n{p['subcategory']} · {p['attrs']}{variant_note}"
                    )

    st.session_state.messages.append({
        "role": "assistant", "content": answer_text, "products": products,
        "rewritten_query": rewritten_query,
    })
