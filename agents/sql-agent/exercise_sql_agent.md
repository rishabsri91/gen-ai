# Exercises: SQL Agent

Companion to `SQL_Agent.py`. Both exercises attack the same gap: things the
`SYSTEM_PROMPT` *asks* the model to do but nothing in code actually enforces
— the same "prompt-trust vs. code-enforced" gap the retail supervisor
exercises (`agents/multi-agent/exercise_multi_agent.md`) cover for a
different agent.

---

## Exercise 1 — SQL linting (enforce read-only in code)

**Why:** `SYSTEM_PROMPT` says *"Read-only only; no
INSERT/UPDATE/DELETE/ALTER/DROP/CREATE/REPLACE/TRUNCATE"* — but
`execute_sql` (`SQL_Agent.py:65-74`) hands whatever string the model
produces straight to `db.run(query)`, no validation. That rule currently
only exists in English.

**Do this:**
1. Write a `lint_sql(query)` check (a plain function, or inline at the top
   of `execute_sql`) that rejects a query *before* it reaches `db.run()`:
   - Must start with `SELECT` (case-insensitive, after stripping leading
     whitespace/comments) — reject anything else.
   - Must be a **single** statement — reject a `;` followed by more
     non-whitespace content (the classic stacked-statement injection: a
     "SELECT ...; DROP TABLE ..." that looks read-only at a glance).
   - Optional hardening: also reject `PRAGMA` / `ATTACH` even though they
     can appear inside what looks like read-only SQL — they can still leak
     or attach other database files.
2. Wire it into `execute_sql`: on a lint failure, return `"Error: <reason>"`
   — the same string shape the tool already returns for a real SQLite
   exception. That means the existing prompt rule *"If the tool returns
   'Error:', revise the SQL and try again"* keeps working unchanged; you
   don't have to touch the ReAct loop at all.

**Verify:**
- A normal question ("most revenue") is unaffected — still a plain
  `SELECT`, passes the linter, runs as before.
- Call `execute_sql.invoke({"query": "DELETE FROM orders"})` directly —
  must be rejected before touching the DB. Follow up with a `SELECT COUNT(*)
  FROM orders` to confirm nothing was deleted.
- Call it with `"SELECT * FROM orders; DROP TABLE orders;"` — must be
  rejected for being a stacked statement, not merely because `DROP` is a
  banned keyword (i.e. don't just keyword-blocklist the whole string; a
  `product_name` column containing the word "drop" shouldn't false-positive).

---

## Exercise 2 — Exact + semantic cache for repeated questions

**Why:** every question today re-runs the full ReAct loop from scratch —
one LLM call to plan the SQL, the SQL execution, another LLM call to phrase
the final answer — even if it's an exact repeat of something already asked.
`designing-llm-systems/architecture/sample-bot/components.py` already builds
this pattern for a support bot: an **exact cache** (`exact_cache.json`, a
dict keyed by a normalized question string) and a **semantic cache** (a
Chroma collection of embedded past questions, matched by cosine similarity
above a threshold). This exercise ports that same two-tier cache onto SQL
questions, so a repeat — or a close paraphrase — skips the agent entirely.

**A design decision you have to make and state up front:** cache the SQL
query only, or the SQL *and* the final natural-language answer?
- **SQL only** → a cache hit still re-runs the query against the live DB
  (so results reflect current data) and only skips the "figure out what SQL
  to write" LLM call.
- **SQL + final answer** → a true zero-LLM-call hit, but risks returning a
  stale answer if the underlying data changed since it was cached.

Pick one, and say why, in a comment at the top of your cache code.

**Do this:**
1. **Exact cache** — mirror `normalise()` / `exact_lookup()` / `cache_store()`
   from `components.py`: a `sql_cache.json` file mapping a normalized
   question (lowercased, punctuation stripped) → the SQL that answered it
   (and, per your design decision, optionally the final answer text too).
2. **Semantic cache** — mirror `cache_collection()` / `semantic_lookup()`:
   a `chromadb.PersistentClient` collection storing embedded past questions,
   with `{"sql": ...}` (and maybe `{"answer": ...}`) metadata, matched with
   cosine similarity above a threshold (start at `0.85`). You'll need an
   embeddings client the same way `components.py`'s `embed()` does — reuse
   the Element gateway pattern already in `SQL_Agent.py`, pointed at an
   embedding deployment (e.g. `text-embedding-3-small`) instead of the chat
   deployment.
3. In the main loop, **before** calling `agent_executor.invoke(...)`, check
   the exact cache, then the semantic cache. On a hit, skip the agent
   entirely — call `execute_sql.invoke({"query": cached_sql})` directly (or
   `db.run(cached_sql)`) and print the result. No ReAct loop, no extra LLM
   calls beyond the one embedding call for the semantic lookup.
4. On a miss, run the agent as today, then pull the **actual SQL that was
   executed** (not the model's prose answer) out of `execute_sql`'s last
   successful call, and store that in both caches.
5. Print which path was taken each turn — e.g. `[cache: exact hit]` /
   `[cache: semantic hit, similarity=0.91]` / `[cache: miss — ran agent]` —
   so it's visible which questions are actually bypassing the LLM.

**Verify:**
- Ask "most revenue" twice in a row. The second time should print an exact
  cache hit and skip straight to running the cached SQL — no `Tool call:` /
  `Tool output:` chatter from a fresh ReAct loop, just the one direct
  `execute_sql` call.
- Ask a paraphrase, e.g. "what product made us the most money" — should
  register as a **semantic** hit (not exact), and you should be able to
  print the similarity score that triggered it.
- Ask something unrelated, e.g. "how many orders were cancelled" — should
  miss both caches and fall through to the full agent, same as today.
- Delete `sql_cache.json` and clear the Chroma collection — behavior should
  return to today's baseline (every question runs the full agent).
