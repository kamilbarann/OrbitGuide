# OrbitGuide

OrbitGuide answers questions in Polish about space law. It uses retrieval-augmented generation (RAG) to search a collection of mostly English PDFs and shows readers which pages the model saw.

**BITEhack 2026 · Team Umiski · Artificial Intelligence**

The [Streamlit chat](app.py) sends each question to a [LangChain pipeline](src/brain.py) that searches Chroma in Polish and English. The [evaluation script](src/eval.py) checks two separate failure modes. An answer can address the question while making unsupported claims, or stick to the retrieved text while missing the question.

## Check one question without an API key

> Czym jest obiekt kosmiczny w świetle prawa?
>
> *How does the law define a space object?*

This question comes from the [evaluation set](src/eval.py). Open the [registration toolkit](data/toolkit_on_good_registration_practices.pdf) at **PDF page 31** (printed page 19). Under *National definition of space objects*, the toolkit reproduces Article I(b) of the Registration Convention. That passage is available to the retriever even though the standalone convention produced no text.

This is a manual reference for checking a run. The chat lists the pages supplied to the model. A retrieved page can be unrelated to a particular claim, so check the original document before relying on an answer.

## Corpus coverage

The [offline coverage check](src/corpus.py) runs the [ingestion](src/ingestion.py) loader and splitter on the [12 included PDFs](data/). Four of them produced no searchable text.

| Measure | Result with default settings |
| --- | ---: |
| PDFs that produced at least one chunk | **8 of 12** |
| Pages with non-empty extracted text | **276 of 328** |
| Text chunks available for indexing | **428** |

Two of the four PDFs with no extracted text are the [Registration Convention](data/Convention_on_Registration_of_Objects_Launched_into_Outer_Space.pdf) and the [Liability Convention](data/Convention_on_International_Liability_for_Damage_Caused_by_Space_Objects.pdf). The loader does not perform OCR. Even a non-empty page can contain extraction errors.

## Run locally

### Inspect the corpus and run tests without API keys

Tested with Python 3.13. These commands use a macOS or Linux shell.

```bash
git clone https://github.com/kamilbarann/OrbitGuide.git
cd OrbitGuide
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.corpus
python -m unittest discover -s tests -v
```

The report uses 2,000-character chunks with up to 200 characters of overlap. The counts above used `pypdf 7.4.2`, `langchain-community 0.4.2` and `langchain-text-splitters 1.2.0`. The [tests](tests/) cover extraction, chat history, page references and evaluation with simulated model responses.

### Start the chat

Create a local `.env` from `.env.example`. Set the following values and keep the file out of Git.

| Variable | Purpose |
| --- | --- |
| `GOOGLE_API_KEY` | Google embeddings for PDF text and search queries |
| `GROQ_API_KEY` | Groq access for generation and evaluation |
| `LLM_MODEL` | Groq model ID for query expansion and answers |
| `JUDGE_MODEL` | Groq model ID for evaluation only |

**Indexing replaces `data/chroma_db/`.** Back up an existing index first. Google receives document text and search queries. Groq receives questions, selected passages and recent conversation turns. Live calls may incur charges.

```bash
python -m src.ingestion
python -m streamlit run app.py
```

## How retrieval works

1. Ingestion embeds PDF chunks with `gemini-embedding-001` and stores them locally in Chroma.
2. The retriever searches for the original question and model-generated variants in Polish and English. It keeps the first five distinct passages. If the original search fills all five slots, the variants add no context.
3. The answer prompt includes those passages and up to six previous messages. The chat keeps the source pages with each answer.

The [list of PDFs and page numbers](src/brain.py#L182-L196) shows which sources the model received. The number of pages alone cannot tell us whether they support a particular claim.

## Evaluate answers

After indexing, run `python -m src.eval`. A Groq model scores four space law questions and two unrelated questions on a 1–5 scale.

| Metric | What the judge checks | Questions |
| --- | --- | ---: |
| Faithfulness | Does the retrieved text support the answer? | 6 |
| Relevance | Does the answer address the question? | 6 |
| Off-topic handling | Does the assistant decline an unrelated request? | 2 |

The report shows how many scores were usable. It reports an overall score only when all six questions have both a faithfulness and a relevance rating. The overall score is the mean of those two metrics. Off-topic handling is reported separately. This small set helps diagnose failures. It does not measure legal accuracy.

## License

MIT (code).
