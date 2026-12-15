# ASTU Study Companion

An AI study agent that answers questions from your own lecture notes and PDFs, cites the file and page, and can also write practice quizzes and study plans.

**Live demo:** https://astu-study-companion-fvsrqpwxesrufsfweexh4y.streamlit.app/

<!-- Add 1-2 screenshots of the app here: ![Chat screenshot](screenshot.png) -->

## What it does

- **Search notes (RAG):** finds the most relevant pages in your notes and answers only from them, with file name and page citations. If the answer is not in the notes, it says so.
- **Quiz maker:** creates multiple-choice practice questions on a topic from your notes.
- **Study planner:** builds a day-by-day plan from what your notes cover.
- **Agent behavior:** the model decides which tool to use for each message and remembers the conversation.
- **Saved chat history** in SQLite.

## How it works

1. `SimpleDirectoryReader` loads the `.txt` and `.pdf` files from `Lecture_notes/` (one document per PDF page).
2. Text is split into chunks and embedded locally with `BAAI/bge-small-en-v1.5` (FastEmbed), so there are no embedding API limits.
3. Chunks are stored in a LlamaIndex vector index (`storage/`).
4. A LlamaIndex `FunctionAgent` powered by Gemini chooses between three tools: `search_notes`, `make_quiz`, `make_study_plan`.
5. Streamlit provides the chat interface; SQLite stores the history.

## Tech stack

Python 3.12 · LlamaIndex · Google Gemini API · FastEmbed · Streamlit · SQLite · uv

## Project structure

| File | Purpose |
|---|---|
| `app.py` | Streamlit chat interface |
| `agent.py` | Agent and its three tools |
| `rag_core.py` | Index building/loading, retriever, query engine |
| `db.py` | SQLite chat history |
| `study_compaion.py` | Simple terminal version (RAG only) |
| `Lecture_notes/` | Your notes and PDFs |

## Run it locally

```bash
uv sync
# Windows PowerShell:
$env:GOOGLE_API_KEY="your-key"
uv run streamlit run app.py
```

Get a free key at https://aistudio.google.com/apikey. To use your own files, put them in `Lecture_notes/` and delete the `storage/` folder so the index is rebuilt.

## Limitations
## Evaluation

I tested the agent on 6 questions generated from the notes (the source page is known), plus 4 unrelated questions and 3 tool-selection prompts.

| Metric | Result |
|---|---|
| Right page ranked first | 83% (5/6) |
| Right page in top 3 | 100% (6/6) |
| Answers judged correct | 83% (5/6) |
| Answers with a citation | 100% |
| Unrelated questions refused | 100% (4/4) |
| Agent chose the right tool | 100% (3/3) |
| Median answer time | 1.4 s |

Limits: small test set, and Gemini both wrote the questions and judged the answers, so treat this as a rough guide.
- Answers are only as good as the text in the notes (scanned or image-only PDFs need OCR).
- On the public demo, all visitors share one chat history and one Gemini quota.

## What I learned

Building a RAG pipeline end to end, working around API rate limits with local embeddings, giving an LLM tools (agents), and deploying to Streamlit Cloud.
