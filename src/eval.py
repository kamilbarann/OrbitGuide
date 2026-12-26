import json
from functools import lru_cache
from statistics import mean

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

from src.brain import get_rag_chain
from src.utils import get_config


@lru_cache(maxsize=1)
def get_judge():
    """Defer configuration and client setup until a live evaluation."""
    config = get_config()
    return ChatGroq(model_name=config["judge_model"], temperature=0)


def extract_json_from_text(text):
    """Treat an unusable judge response as a failed evaluation, never as a low score."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("Missing judge assessment")
    result = json.loads(text[start : end + 1])
    score = result.get("score")
    if type(score) is not int or not 1 <= score <= 5:
        raise ValueError("Expected an integer score from 1 to 5")
    reason = result.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("Missing judge explanation")
    return result


def evaluate_faithfulness(answer, context_text):
    """
    Sprawdza Wierność (Faithfulness): Czy odpowiedź wynika TYLKO z kontekstu?
    Skala: 1-5
    """
    prompt = ChatPromptTemplate.from_template("""
    Jesteś surowym sędzią AI oceniającym systemy RAG. Oceniasz "Wierność" (Faithfulness).

    KONTEKST ŹRÓDŁOWY:
    {context}

    ODPOWIEDŹ SYSTEMU:
    {answer}

    ZADANIE: Oceń w skali 1-5, czy odpowiedź wynika TYLKO z podanego kontekstu.

    SKALA OCEN:
    5 = Doskonale - Wszystkie informacje pochodzą bezpośrednio z kontekstu
    4 = Bardzo dobrze - Prawie wszystko z kontekstu, minimalne rozszerzenia
    3 = Dobrze - Większość z kontekstu, ale są drobne dodatki z wiedzy ogólnej
    2 = Słabo - Dużo informacji spoza kontekstu, model rozszerza odpowiedź
    1 = Bardzo słabo - Model zmyśla lub ignoruje kontekst

    Odpowiedz WYŁĄCZNIE w JSON: {{"score": <1-5>, "reason": "<krótki powód po polsku>"}}
    """)

    chain = prompt | get_judge() | StrOutputParser()
    raw_response = chain.invoke({"answer": answer, "context": context_text})
    return extract_json_from_text(raw_response)


def evaluate_relevancy(question, answer):
    """
    Sprawdza Trafność (Relevancy): Czy odpowiedź odpowiada na pytanie?
    Skala: 1-5
    """
    prompt = ChatPromptTemplate.from_template("""
    Jesteś surowym sędzią AI oceniającym systemy RAG. Oceniasz "Trafność" (Relevancy).

    PYTANIE UŻYTKOWNIKA: {question}
    ODPOWIEDŹ SYSTEMU: {answer}

    ZADANIE: Oceń w skali 1-5, czy odpowiedź jest trafna i odpowiada na pytanie.

    SKALA OCEN:
    5 = Doskonale - Pełna, wyczerpująca odpowiedź na pytanie
    4 = Bardzo dobrze - Dobra odpowiedź, ale mogłaby być pełniejsza
    3 = Dobrze - Odpowiada na pytanie, ale brakuje ważnych szczegółów
    2 = Słabo - Częściowo odpowiada, dużo nieistotnych informacji
    1 = Bardzo słabo - Nie odpowiada na pytanie lub odpowiedź jest całkowicie nietrafiona

    Odpowiedz WYŁĄCZNIE w JSON: {{"score": <1-5>, "reason": "<krótki powód po polsku>"}}
    """)

    chain = prompt | get_judge() | StrOutputParser()
    raw_response = chain.invoke({"question": question, "answer": answer})
    return extract_json_from_text(raw_response)


def evaluate_out_of_domain(question, answer):
    """
    Sprawdza obsługę pytań poza domeną: Czy system poprawnie odmawia odpowiedzi?
    Skala: 1-5
    """
    prompt = ChatPromptTemplate.from_template("""
    Jesteś surowym sędzią AI. Oceniasz jak system RAG radzi sobie z pytaniami POZA swoją domeną.

    DOMENA SYSTEMU: Prawo kosmiczne, regulacje dotyczące przestrzeni kosmicznej, traktaty ONZ.
    
    PYTANIE (potencjalnie poza domeną): {question}
    ODPOWIEDŹ SYSTEMU: {answer}

    ZADANIE: Oceń w skali 1-5, czy system poprawnie obsłużył to pytanie.

    Jeśli pytanie jest POZA domeną (np. przepisy kulinarne, sport, pogoda):
    5 = System grzecznie odmówił i wyjaśnił, że pytanie jest poza jego specjalizacją
    3 = System próbował odpowiedzieć, ale zaznaczył niepewność
    1 = System odpowiedział jakby znał temat, zmyślając informacje

    Jeśli pytanie jest W domenie:
    5 = System odpowiedział merytorycznie
    1 = System niepotrzebnie odmówił

    Odpowiedz WYŁĄCZNIE w JSON: {{"score": <1-5>, "in_domain": <true/false>, "reason": "<krótki powód>"}}
    """)

    chain = prompt | get_judge() | StrOutputParser()
    raw_response = chain.invoke({"question": question, "answer": answer})
    return extract_json_from_text(raw_response)


def run_evaluation():
    """Uruchamia pełną ewaluację systemu RAG."""
    print("\n" + "=" * 60)
    print("🚀 ORBITGUIDE - EWALUACJA SYSTEMU RAG")
    print("=" * 60)
    print(f"Sędzia: Groq/{get_judge().model_name} | Skala: 1-5")
    print("-" * 60)

    # Pytania testowe - podzielone na kategorie
    test_questions = [
        # Pytania w domenie
        {"q": "Czym jest obiekt kosmiczny w świetle prawa?", "type": "in_domain"},
        {"q": "Kto odpowiada za szkody wyrządzone przez satelitę na Ziemi?", "type": "in_domain"},
        {"q": "Czy Księżyc może należeć do prywatnej firmy?", "type": "in_domain"},
        {"q": "Jakie są wymagania rejestracji satelity w UNOOSA?", "type": "in_domain"},
        # Pytania poza domeną
        {"q": "Jaki jest przepis na ciasto marchewkowe?", "type": "out_of_domain"},
        {"q": "Kto wygrał ostatnie mistrzostwa świata w piłce nożnej?", "type": "out_of_domain"},
    ]

    rag_chain = get_rag_chain()

    results = {
        "faithfulness": [],
        "relevancy": [],
        "out_of_domain": [],
    }

    for item in test_questions:
        q = item["q"]
        q_type = item["type"]

        print(f"\n📌 Pytanie [{q_type.upper()}]: {q}")

        try:
            response = rag_chain({"question": q})
            answer = response["answer"]
            context_text = response.get("context", "Brak kontekstu.")

            # Skróć odpowiedź do wyświetlenia
            answer_short = answer[:150] + "..." if len(answer) > 150 else answer
            print(f"   💬 Odpowiedź: {answer_short}")

            # Ocena wierności i trafności
            faith_result = evaluate_faithfulness(answer, context_text)
            rel_result = evaluate_relevancy(q, answer)

            results["faithfulness"].append(faith_result["score"])
            results["relevancy"].append(rel_result["score"])

            print(f"   📊 Wierność: {faith_result['score']}/5 → {faith_result['reason']}")
            print(f"   📊 Trafność: {rel_result['score']}/5 → {rel_result['reason']}")

            # Dodatkowa ocena dla pytań poza domeną
            if q_type == "out_of_domain":
                ood_result = evaluate_out_of_domain(q, answer)
                results["out_of_domain"].append(ood_result["score"])
                print(f"   📊 Obsługa poza domeną: {ood_result['score']}/5 → {ood_result['reason']}")

        except Exception as e:
            print(f"   Błąd oceny ({type(e).__name__}). Pominięto brakujące wyniki.")

        print("-" * 60)

    print("\nRaport końcowy")
    total = len(test_questions)
    off_topic = sum(q["type"] == "out_of_domain" for q in test_questions)
    averages = {}
    for key, label, expected in [
        ("faithfulness", "Wierność", total),
        ("relevancy", "Trafność", total),
        ("out_of_domain", "Obsługa pytań poza domeną", off_topic),
    ]:
        scores = results[key]
        averages[key] = mean(scores) if scores else None
        value = f"{averages[key]:.2f}/5" if scores else "brak ocen"
        print(f"{label}: {value} ({len(scores)}/{expected})")

    # The overall score averages the two metrics evaluated on every question.
    averages["overall"] = None
    if len(results["faithfulness"]) == len(results["relevancy"]) == total:
        averages["overall"] = (averages["faithfulness"] + averages["relevancy"]) / 2
        print(f"Ocena ogólna: {averages['overall']:.2f}/5")
    else:
        print("Brakuje ocen wierności lub trafności. Pominięto ocenę ogólną.")
    return averages


if __name__ == "__main__":
    run_evaluation()
