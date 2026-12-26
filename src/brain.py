import os
from pathlib import PureWindowsPath

from langchain_chroma import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_groq import ChatGroq

from src.utils import get_config

_CACHED_CHAIN = None
_VECTORSTORE = None
use_groq = True  # False, aby używać modeli Google zamiast Groq
cot_system_template = """Jesteś OrbitGuide - asystentem pomagającym firmom i startupom w zrozumieniu prawa kosmicznego.

{chat_history}

Dokumenty źródłowe:
{context}

Pytanie: {question}

Zasady odpowiedzi:
- NIE PRZEDSTAWIAJ SIĘ - przejdź od razu do odpowiedzi
- Pisz po polsku z poprawną gramatyką
- Jeśli pytanie nawiązuje do poprzedniej rozmowy, wykorzystaj kontekst
- Zakładaj, że użytkownik to przedstawiciel firmy planującej misję kosmiczną
- Tłumacz język prawniczy na praktyczne wskazówki
- Jeśli pytanie nie dotyczy prawa kosmicznego, powiedz krótko że specjalizujesz się tylko w tej dziedzinie
- Jeśli to powitanie, odpowiedz krótko
- Opieraj się tylko na dokumentach, nie zmyślaj

Odpowiedź:"""

COT_PROMPT = PromptTemplate(
    template=cot_system_template, input_variables=["context", "question", "chat_history"]
)


def get_resources():
    """Inicjalizuje i cache'uje bazę oraz embeddingi"""
    global _VECTORSTORE
    if _VECTORSTORE is not None:
        return _VECTORSTORE

    config = get_config()
    embeddings = GoogleGenerativeAIEmbeddings(
        model=config["embedding_model"], google_api_key=config["google_api_key"]
    )

    _VECTORSTORE = Chroma(
        persist_directory=config["chroma_path"], embedding_function=embeddings
    )
    return _VECTORSTORE


def get_rag_chain():
    global _CACHED_CHAIN
    if _CACHED_CHAIN is not None:
        return _CACHED_CHAIN

    config = get_config()

    if not os.path.exists(config["chroma_path"]):
        raise FileNotFoundError("Brak bazy. Uruchom najpierw ingestion.")

    # Embeddingi takie same jak przy tworzeniu bazy
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        task_type="retrieval_query",
        google_api_key=config["google_api_key"],
    )

    vectorstore = Chroma(
        persist_directory=config["chroma_path"],
        embedding_function=embeddings,
        collection_metadata={"hnsw:space": "cosine"},
    )

    retriever = vectorstore.as_retriever(search_kwargs={"k": config["retrieval_k"]})

    # Inicjalizacja LLM (Groq lub Google)
    if not use_groq:
        llm = ChatGoogleGenerativeAI(
            model=config["llm_model"],
            google_api_key=config["google_api_key"],
            temperature=config["temperature"],
        )
    else:
        llm = ChatGroq(
            model_name=config["llm_model"],
            temperature=config["temperature"],
            max_tokens=1024,
        )

    # --- FUNKCJA EKSPANSJI ZAPYTANIA ---
    def get_expanded_docs_and_context(query_dict):
        """
        Zwraca słownik z:
        - 'context': połączony tekst dokumentów (dla LLM)
        - 'docs': lista dokumentów z metadanymi (dla źródeł)
        """
        question = query_dict["question"]

        # Prompt do generowania wariantów pytań (PL + EN dla lepszego dopasowania do dokumentów)
        expansion_prompt = f"""Jesteś ekspertem od wyszukiwania w dokumentacji prawnej NASA/ESA/UNOOSA.
        
Pytanie użytkownika: {question}

Wygeneruj dokładnie 3 alternatywne warianty tego pytania:
1. Wariant techniczny po polsku (używając terminologii prawniczej)
2. Wariant po angielsku (dokumenty źródłowe są głównie w języku angielskim)
3. Wariant po angielsku z kluczowymi terminami (space law, treaty, liability, registration, etc.)

Zwróć TYLKO 3 warianty, każdy w nowej linii, bez numeracji ani dodatkowych wyjaśnień."""

        try:
            response = llm.invoke(expansion_prompt)
            expanded_text = (
                response.content if hasattr(response, "content") else str(response)
            )
            expanded_queries = expanded_text.strip().split("\n")
        except Exception as e:
            print(f"⚠️ Problem z ekspansją: {e}")
            expanded_queries = []

        all_docs = []
        # Szukamy dla pytania oryginalnego ORAZ wariantów
        search_queries = [question] + [q.strip() for q in expanded_queries if q.strip()]

        for q in search_queries:
            docs = retriever.invoke(q)
            all_docs.extend(docs)

        # Usuwanie duplikatów (zachowując dokumenty z metadanymi)
        unique_contents = set()
        final_docs = []
        for doc in all_docs:
            if doc.page_content not in unique_contents:
                unique_contents.add(doc.page_content)
                final_docs.append(doc)
        
        # Ograniczenie do max 5 dokumentów aby nie przekroczyć limitu tokenów
        final_docs = final_docs[:5]

        context_text = "\n\n".join(doc.page_content for doc in final_docs)
        
        return {
            "context": context_text,
            "docs": final_docs
        }

    # --- GLÓWNY PIPELINE ---
    def run_chain(query_dict):
        """Pipeline który zwraca odpowiedź LLM wraz z dokumentami źródłowymi."""
        result = get_expanded_docs_and_context(query_dict)
        context = result["context"]
        docs = result["docs"]
        
        # Pobierz historię rozmowy (jeśli jest)
        chat_history = query_dict.get("chat_history", "")
        
        # Generowanie odpowiedzi przez LLM
        prompt_text = COT_PROMPT.format(
            context=context, 
            question=query_dict["question"],
            chat_history=chat_history
        )
        response = llm.invoke(prompt_text)
        answer = response.content if hasattr(response, "content") else str(response)
        
        return {
            "answer": answer,
            "context": context,
            "docs": docs
        }

    _CACHED_CHAIN = run_chain
    return _CACHED_CHAIN


def group_sources(docs):
    """Group context chunks by PDF, converting zero-based page indices once."""
    grouped = {}
    for doc in docs:
        source = doc.metadata.get("source")
        if not source:
            continue
        # Both POSIX and Windows paths can occur in a persisted index.
        name = PureWindowsPath(source).name
        pages = grouped.setdefault(name, set())
        page = doc.metadata.get("page")
        if type(page) is int and page >= 0:
            pages.add(page + 1)

    return [{"name": name, "pages": sorted(pages)} for name, pages in grouped.items()]


def get_astro_answer(query_text, messages=None):
    """Return an answer and the PDF pages supplied to the model for this turn."""
    # Formatowanie historii rozmowy (ostatnie 3 wymiany)
    chat_history = ""
    if messages and len(messages) > 0:
        # Bierzemy ostatnie 6 wiadomości (3 wymiany user+assistant)
        recent = messages[-6:]
        history_lines = []
        for m in recent:
            role = "Użytkownik" if m["role"] == "user" else "Asystent"
            # Skracamy długie odpowiedzi
            content = m["content"][:200] + "..." if len(m["content"]) > 200 else m["content"]
            history_lines.append(f"{role}: {content}")
        if history_lines:
            chat_history = "Historia rozmowy:\n" + "\n".join(history_lines)
    
    # Detekcja powitań i small-talk - nie potrzebujemy źródeł
    greetings = [
        "hej", "cześć", "siema", "witaj", "dzień dobry", "dobry wieczór",
        "hello", "hi", "hey", "co słychać", "jak się masz", "co tam",
        "co robisz", "jak leci", "co u ciebie", "siemka", "yo", "elo",
        "witam", "dzięki", "dziękuję", "ok", "okej", "super", "fajnie"
    ]
    is_greeting = query_text.lower().strip().rstrip("!?. ,") in greetings
    chain = get_rag_chain()
    result = chain({"question": query_text, "chat_history": chat_history})

    docs = result.get("docs", [])
    if not docs and not is_greeting:
        return {"answer": "Brak danych w bazie dokumentacji.", "sources": []}

    return {
        "answer": result["answer"],
        "sources": [] if is_greeting else group_sources(docs),
    }


def quick_chat():
    print("OrbitGuide (q / exit)")
    while True:
        try:
            query = input("\nTy: ")
        except EOFError:
            break
        if query.strip().lower() in {"q", "exit"}:
            break

        result = get_astro_answer(query)
        print(f"\nOrbitGuide: {result['answer']}")
        if result["sources"]:
            print("\nDokumenty w kontekście modelu:")
            for source in result["sources"]:
                pages = ", ".join(map(str, source["pages"]))
                suffix = f" (str. {pages})" if pages else ""
                print(f"- {source['name']}{suffix}")


if __name__ == "__main__":
    quick_chat()
