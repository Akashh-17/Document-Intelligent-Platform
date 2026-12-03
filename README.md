# Document Intelligence Platform

A multi-agent RAG assistant that answers questions from your documents and the web,
cites its sources, checks its own answers, and says so when it can't find one.

**Stack:** Python · LangGraph · LangChain · FastAPI · ChromaDB · Groq · React + TypeScript

---

## Features

- **Multi-agent workflow.** Four agents work together: a planner routes each question,
  a document analyst searches your files, a web researcher searches the internet, and a
  fact verifier writes and checks the final answer.
- **Cited answers.** Every claim carries a citation. Click one and the source PDF opens
  beside the chat on the cited page with the passage highlighted.
- **Hybrid retrieval.** Keyword search (BM25) and vector search are combined with
  Reciprocal Rank Fusion, then re-ranked with a cross-encoder.
- **Answer verification.** Citations and claims are checked against the retrieved
  sources, and the answer is revised once if something isn't supported.
- **Honest "no answer".** When no reliable source exists, the system says so and shows
  what it searched, instead of guessing.
- **Guardrails.** PII masking, prompt-injection detection, cleaning of instruction-like
  text from retrieved passages, output redaction, and rate limiting.
- **Web search.** Several search engines are queried in parallel, merged, re-ranked, and
  the top pages are read, with caching and fallbacks when an engine fails.
- **Follow-ups.** Requests like "make it shorter" or "translate that" reshape the last
  answer from the same sources without searching again.
- **Live streaming UI.** Answers and a step-by-step research trace stream to the browser
  over Server-Sent Events.

## How it works

```mermaid
flowchart TD
    U([User message]) --> GI[Input guardrails<br/>PII masking · injection check]
    GI -->|blocked| GO
    GI --> IR{Intent router}
    IR -->|small talk / rework last answer| C
    IR -->|question| P[Query Planner]
    P -->|documents| DA[Document Analyst]
    P -->|web| WR[Web Researcher]
    P -->|both, in parallel| DA & WR
    P -->|decline| D[Fixed refusal]
    DA -->|nothing found| WR
    DA --> A{Evidence?}
    WR --> A
    A -->|none| NA[Honest no-answer]
    A -->|found| C[Fact Verifier: write]
    C --> V[Fact Verifier: check<br/>citations + groundedness]
    V -->|unsupported claim| C
    V --> GO[Output guardrails]
    NA --> GO
    D --> GO
    GO --> R([Answer · citations · confidence])
```

| Agent | Role |
|---|---|
| **Query Planner** | Rewrites the question so it stands alone, then routes it to documents, the web, both, or a direct reply. |
| **Document Analyst** | Searches your library: hybrid search, whole-document reading, neighbouring passages, summaries, document comparison, and a calculator. |
| **Web Researcher** | Searches the web, reads the top pages, and looks up background on Wikipedia. |
| **Fact Verifier** | Writes the answer, checks every citation and claim, and revises once if needed. |

All agents write evidence into one per-turn citation registry, so citation numbers stay
consistent even when agents run in parallel.

## Getting started

**Requirements:** Python 3.12 with [uv](https://docs.astral.sh/uv/), Node 20+, and a free
[Groq API key](https://console.groq.com/keys).

```bash
cp .env.example .env          # add your GROQ_API_KEY
uv sync
uv run uvicorn rag_agent.api:app --reload --port 8000
```

In a second terminal:

```bash
cd frontend
npm install
npm run dev                   # open http://localhost:5173
```

The embedding and re-ranking models (~150 MB) download once on first start. Then upload
PDF, text or Markdown files and start asking questions.

**Optional settings** (see `.env.example` for the full list):

- `SEED_SAMPLE_DOCS=true` indexes a small sample library at startup so you can try the
  app immediately.
- `TAVILY_API_KEY` makes web search more reliable.
- `LANGSMITH_API_KEY` enables tracing and feedback.

## Tests

```bash
uv run pytest
```

The tests run offline with no API key. They drive the real LangGraph workflow with
scripted fake models, so routing, parallel agents, revision loops and failure handling
are tested deterministically.

## Project layout

```
src/rag_agent/
  agents/        workflow graph, intent router, planner, researchers, verifier
  tools/         document, web and verification tools
  retrieval/     BM25, rank fusion, re-ranking, hybrid search
  guardrails/    PII masking, injection detection, sanitising, output checks, rate limit
  websearch.py   multi-engine web search pipeline
  api.py         FastAPI app          streaming.py   workflow events to SSE
  llms.py        model configuration and fallbacks
frontend/src/    React UI: chat, research trace, citations, PDF viewer, library
tests/           offline test suite
```

For a deeper walkthrough of the design, see [GUIDE.md](GUIDE.md).

## License

MIT. See [LICENSE](LICENSE).
