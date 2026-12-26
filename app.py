from html import escape

import streamlit as st

from src.brain import get_astro_answer, get_rag_chain

st.set_page_config(
    page_title="OrbitGuide",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# CSS
st.markdown(
    """
<style>
    :root {
        --bg-primary: #0f1419;
        --bg-secondary: #192734;
        --bg-card: #22303c;
        --border: #38444d;
        --text: #ffffff;
        --text-muted: #8899a6;
        --accent: #1d9bf0;
        --success: #00ba7c;
    }
    
    .header, .msg-user, .msg-bot, .source { font-family: system-ui, sans-serif; }
    
    .stApp { background: linear-gradient(180deg, #0f1419 0%, #15202b 100%); }
    [data-testid="stAppViewContainer"] { background: transparent; }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stSidebar"] { display: none; }
    
    .header {
        background: linear-gradient(135deg, #1d9bf0 0%, #00ba7c 100%);
        padding: 28px 32px;
        border-radius: 12px;
        margin-bottom: 20px;
    }
    .header h1 { color: white; font-size: 1.8em; font-weight: 600; margin: 0 0 4px 0; }
    .header p { color: rgba(255,255,255,0.85); font-size: 0.95em; margin: 0; }
    
    .status {
        background: rgba(0,186,124,0.12);
        color: #00ba7c;
        padding: 8px 14px;
        border-radius: 16px;
        font-size: 0.8em;
        display: inline-block;
        margin-top: 12px;
    }
    
    .msg-user {
        background: var(--bg-card);
        border-radius: 10px;
        padding: 14px 18px;
        margin: 10px 0;
        border-left: 3px solid var(--accent);
    }
    .msg-user-label { color: var(--accent); font-size: 0.75em; font-weight: 600; margin-bottom: 6px; text-transform: uppercase; }
    .msg-user-text { color: var(--text); font-size: 0.95em; line-height: 1.5; }
    
    .msg-bot {
        background: var(--bg-card);
        border-radius: 10px;
        padding: 14px 18px;
        margin: 10px 0;
        border-left: 3px solid var(--success);
    }
    .msg-bot-label { color: var(--success); font-size: 0.75em; font-weight: 600; text-transform: uppercase; }
    .msg-bot-text { color: var(--text); font-size: 0.95em; line-height: 1.6; }
    
    .msg-user-text, .msg-bot-text { white-space: pre-wrap; overflow-wrap: anywhere; }

    .source {
        background: var(--bg-primary);
        padding: 10px 14px;
        border-radius: 6px;
        margin: 6px 0;
        border: 1px solid var(--border);
        display: flex;
        gap: 12px;
        justify-content: space-between;
    }
    .source-name { color: var(--text); font-size: 0.85em; overflow-wrap: anywhere; }
    .source-pages { color: #b6c6d3; font-size: 0.85em; flex-shrink: 0; }
    
    .empty { text-align: center; padding: 40px; color: var(--text-muted); }
    
    [data-testid="stChatInput"] > div { background: var(--bg-secondary); border: 1px solid var(--border); border-radius: 10px; }
    [data-testid="stChatInput"] textarea { color: var(--text) !important; }
    .streamlit-expanderHeader { background: var(--bg-card) !important; border: 1px solid var(--border) !important; border-radius: 6px !important; }
</style>
""",
    unsafe_allow_html=True,
)

# Header
st.markdown(
    """
    <div class="header">
        <h1>OrbitGuide</h1>
        <p>Asystent ds. prawa kosmicznego</p>
    </div>
    """,
    unsafe_allow_html=True,
)


def render_message(message):
    """Render a turn and its original retrieval context, including on reruns."""
    is_user = message["role"] == "user"
    kind, label = ("user", "Pytanie") if is_user else ("bot", "OrbitGuide")
    st.html(
        f'<div class="msg-{kind}">'
        f'<div class="msg-{kind}-label">{label}</div>'
        f'<div class="msg-{kind}-text">{escape(message["content"])}</div>'
        "</div>"
    )

    sources = message.get("sources", [])
    if sources:
        with st.expander(f"Dokumenty w kontekście modelu ({len(sources)})"):
            st.caption("Numery stron dotyczą pliku PDF. Sprawdź odpowiedź w oryginale.")
            for source in sources:
                pages = ", ".join(map(str, source["pages"]))
                page_label = f"str. {pages}" if pages else "brak numeru strony"
                st.html(
                    '<div class="source">'
                    f'<span class="source-name">{escape(source["name"])}</span>'
                    f'<span class="source-pages">{escape(page_label)}</span>'
                    "</div>"
                )


try:
    with st.spinner("Inicjalizacja..."):
        get_rag_chain()
    st.markdown('<div class="status">System gotowy</div>', unsafe_allow_html=True)
except FileNotFoundError:
    st.error("Brak indeksu dokumentów. Uruchom python -m src.ingestion.")
    st.stop()
except Exception:
    st.error("Nie udało się uruchomić aplikacji. Sprawdź konfigurację i indeks.")
    st.stop()

messages = st.session_state.setdefault("messages", [])
for message in messages:
    render_message(message)

prompt = st.chat_input("Wpisz pytanie o prawo kosmiczne…")
if not messages and not prompt:
    st.markdown(
        '<div class="empty">Przykładowe pytanie<br>'
        'Czym jest obiekt kosmiczny w świetle prawa?</div>',
        unsafe_allow_html=True,
    )

if prompt:
    question = {"role": "user", "content": prompt}
    render_message(question)
    with st.spinner("Szukam w dokumentach…"):
        try:
            result = get_astro_answer(prompt, messages)
        except Exception:
            st.error("Nie udało się pobrać odpowiedzi. Spróbuj ponownie.")
            st.stop()

    answer = {
        "role": "assistant",
        "content": result["answer"],
        "sources": result["sources"],
    }
    messages.extend([question, answer])
    render_message(answer)
