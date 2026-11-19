# Exercises — Function Tool Calling & Web Search

---

## Part 1 — Function Tool Calling
> File: `prompt-engineering/function_tool_calling.py`

---

### Exercise 1 — Add a new retail tool

Open `example_7_retail_tool`. Alongside the existing tools, add a second tool called `get_store_hours(city: str)` that returns hardcoded operating hours for a few Walmart cities (e.g. Austin, Dallas, Chicago).

Register it in the `tools` list with its own schema and handling block.

Test with:
> *"What are the store hours for the Walmart in Austin?"*

**What to observe:** Does the model call `get_store_hours` instead of `get_weather`? What happens if you ask a question that doesn't match either tool?

---

### Exercise 2 — Parallel tool calls with retail data

In `example_7_retail_tools`, change the user query to ask about **two orders at the same time**:

> *"What is the status of ORD123 and ORD456?"*

**What to observe:** Print `assistant_message.tool_calls` and count the items. Did the model issue one call or two? How does the `tool_messages` list change compared to a single-order query?

---

### Exercise 3 — Break routing with a bad description

In `example_7_retail_tools`, change the `description` of `get_stock` to:

> *"Get the current status and ETA of an order."*

Run the original query:
> *"Can you check the status of my order ORD123? Also, is the product SKU222 in stock right now?"*

**What to observe:** Which tool does the model call for the stock question now? Fix the description back to something accurate and re-run.

---

## Part 2 — Web Search & Smart Query
> Files: `web_search_tool.py`, `smart_query.py`

---

### Exercise 4 — Test the routing boundary

In `smart_query.py`, run each query below one at a time (edit the `QUERY` constant). For each one, note whether you see `→ Internal tool` or `→ Web search` printed.

```
"What are the store hours for the Walmart in Dallas?"
"What is Walmart's current stock price?"
"How much does Great Value whole milk cost?"
"Who is Walmart's current CEO?"
```

**What to observe:** Where does the boundary fall between internal and external knowledge? What is it about the `instructions` string and tool descriptions that drives this decision?

---

## Part 3 — Research Assistant
> File: `research_assistant.py`

---

### Exercise 5 — Build the research assistant

You need to create a script `research_assistant.py`. Your task is to implement the three steps:

**Step 1 — Generate query variations**
Call the model (no tools) and ask it to rewrite `QUERY` into `NUM_VARIATIONS` distinct search queries. Parse the numbered output into a Python list.

**Step 2 — Web search each variation**
For each variation, call the Responses API with `web_search_preview` enabled. Collect the `output_text` and any citations from `annotations`.

**Step 3 — Synthesise**
Pass all search results back to the model in a single prompt and ask it to produce one coherent final answer.

Test with a retail question:
> *"What are the latest trends in grocery e-commerce?"*

**What to observe:**
- How different are the three query variations the model generates?
- Do different variations surface different sources?
- Does the synthesised answer contain information that no single search returned on its own?
