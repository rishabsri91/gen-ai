# SQL Agent

A LangGraph ReAct agent (one `execute_sql` tool) that answers natural-language
questions over `data.db`. Two ways to run it:

- **`SQL_Agent.py`** — terminal chat loop. Prints each SQL query and its
  result live as the agent runs (see `sql_agent_flow.md` for a full trace).
- **`app.py`** — Streamlit chat UI version of the same agent.

See `sql_agent_flow.md` for a worked case study of how the agent behaves
with no schema given up front, and `exercise_sql_agent.md` for two follow-on
exercises (SQL linting, exact/semantic query caching).

## Streamlit app (`app.py`)

### Setup

```bash
cp .env.example .env
# edit .env and set WMT_LLM_API_KEY (PassPass -> "Element LLM Gateway")
```

Dependencies (`streamlit`, `langchain-openai`, `langgraph`, `pandas`,
`httpx`, `python-dotenv`) are already in the repo-root `requirements.txt`.

### Run

```bash
streamlit run app.py
```

### What it does

- Chat interface — ask things like *"which product made the most revenue?"*
- Every turn, an expander under the assistant's answer shows **every SQL
  query the agent ran** (including failed guesses and schema introspection
  like `PRAGMA table_info`) and its result as a table.
- The last successful, chartable result gets a quick chart automatically:
  a bar chart for labeled results (e.g. "top 5 products by revenue"), or a
  binned histogram for a single raw numeric column across many rows (e.g.
  the spread of individual order values). No chart if nothing numeric came
  back (e.g. a schema-introspection query).
- The DB connection in `app.py` opens `data.db` in SQLite's own read-only
  URI mode — a free, code-level safety net. It's not a substitute for the
  SQL-linting exercise (it won't catch a stacked statement or a clever
  non-SELECT trick), just a cheap layer underneath it.
