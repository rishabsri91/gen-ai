# Case Study: A Day in the Life of the SQL Agent

Companion to `SQL_Agent.py`. This is the story of one real question — *"most
revenue"* — asked against the real `data.db`, told as it actually happened,
tool call by tool call. No steps are invented or simplified for effect; this
is the literal trace, narrated.

## The setup

Our agent is a single character: `agent`, a LangGraph `create_react_agent`
armed with exactly one tool, `execute_sql`, and one instruction worth
noticing for what it *doesn't* say: `SYSTEM_PROMPT` (`SQL_Agent.py:78-87`)
tells it to be "a careful SQLite analyst," to write one `SELECT` at a time,
to keep results short, and to retry when a query errors out. What it never
tells the agent is what tables exist, or what columns they have. The agent
walks in cold, every single conversation, into a database it has never
seen described anywhere in its prompt.

That database — `data.db` — has three tables: `products`, `users`, and
`orders`. It also has two small landmines sitting in plain sight.
`products` has a column literally called `Revenue`, holding values like
`"$89,200"` — a string, not a number, useless for `SUM()`. And half the
column names have spaces in them (`"Product Name"`), which SQLite will
happily reject unless you quote them. Nobody told the agent any of this
either. It's going to have to find out the hard way.

## The story

A user types three words into the chat box: *"most revenue."*

The agent doesn't hesitate. It has seen a thousand schemas shaped roughly
like this one, and it reaches for the most common shape of all — a `sales`
table:

```sql
SELECT product_id, product_name, SUM(revenue) AS total_revenue
FROM sales GROUP BY product_id, product_name
ORDER BY total_revenue DESC LIMIT 5;
```

`execute_sql` comes back with the flattest possible answer: `"Error: no
such table: sales."` There is no `sales` table. There never was.

This is the moment the prompt's one retry instruction earns its keep —
*"if the tool returns 'Error:', revise the SQL and try again"* — and the
agent, to its credit, doesn't guess a second table name. It stops guessing
at the *shape* of the database and asks the database to describe itself:

```sql
SELECT name FROM sqlite_master WHERE type='table';
```

Three names come back: `products`, `users`, `orders`. Now the agent knows
where it's standing, even if it doesn't yet know the floor plan.

It picks `orders` — the right instinct; revenue should come from actual
transactions, not a summary table — but immediately falls back into old
habits, guessing at column names instead of asking for them:

```sql
SELECT product_id, product_name, SUM(order_total) AS total_revenue
FROM orders GROUP BY product_id, product_name
ORDER BY total_revenue DESC LIMIT 5;
```

Wrong again — `"no such column: product_name."` Fair enough; that column
was always going to live in `products`, not `orders`. The agent drops it
and tries a leaner version:

```sql
SELECT product_id, SUM(order_total) AS total_revenue
FROM orders GROUP BY product_id ORDER BY total_revenue DESC LIMIT 5;
```

Wrong a third time — `"no such column: order_total."` `order_total`
*sounds* right. It just isn't what this table calls it.

Three failures in, the agent finally does what it probably should have
done after the very first one: it stops guessing entirely and asks.

```sql
PRAGMA table_info(orders);
```

The answer lays every column bare: `order_id`, `user_id`, `product_id`,
`quantity`, `order_value`, `payment_mode`, `order_date`, `status`,
`delivery_city`, `SKU`. There it is — `order_value`, not `order_total`. One
word off, three failed attempts.

Armed with the real name, the fourth guess is the first one that lands:

```sql
SELECT product_id, SUM(order_value) AS total_revenue
FROM orders GROUP BY product_id ORDER BY total_revenue DESC LIMIT 5;
```

Real numbers, straight out of `data.db`:

```
(12, 31352), (1, 29347), (8, 28395), (22, 28118), (19, 26701)
```

Product `12` is in the lead by a comfortable margin. But a user asking
"most revenue" doesn't want to hear about product `12` — they want a name.
So the agent turns to `products`, and, having just proven that
`PRAGMA table_info` works, immediately forgets the lesson and guesses
again:

```sql
SELECT product_id, name FROM products WHERE product_id IN (12, 1, 8, 22, 19);
```

`"no such column: name."` The real column is `"Product Name"` — capitalized,
spaced, and one that will need quotes to even be legal SQL. This time the
agent doesn't need three tries to learn its lesson; it goes straight to the
source:

```sql
PRAGMA table_info(products);
```

And there it is, along with a quiet warning the agent never has to act on:
that unusable, currency-formatted `Revenue` column sitting right next to
the real one. The agent never touches it — it already has real numbers from
`orders` — but nothing forced that choice. A slightly different question,
asked a slightly different way, could have reached for `products.Revenue`
instead and returned a string of dollar signs where a number belonged.

One more query, this time correct on the first try:

```sql
SELECT product_id, "Product Name" FROM products
WHERE product_id IN (12, 1, 8, 22, 19);
```

Five names come back — Face Wash Gel, Wireless Earbuds Pro, Air Fryer 5L,
Facial Sheet Masks, Phone Case Silicone — and the agent finally has
everything it needs. It stitches the two result sets together and answers:
**Face Wash Gel, at $31,352, is the top earner** — followed by Wireless
Earbuds Pro, Air Fryer 5L, Facial Sheet Masks, and Phone Case Silicone.

Nine tool calls. Two of them introspection. Five of them wrong. Two of
them right. All of it to answer a question that, if the agent had simply
been told the schema on the way in, would have taken exactly one.

## The moral of the story

Nothing failed here in the sense that matters — the final answer is
correct, and every wrong turn was caught and corrected by the agent's own
retry instinct. But "eventually correct" and "efficient" are different
properties, and this trace only has the first one. The entire detour, from
the first `"no such table: sales"` to the last successful query, exists
because `SYSTEM_PROMPT` never once mentions what's actually in the
database. `PRAGMA table_info` isn't a clever trick the agent discovered —
it's the fallback plan for a system that was never given the information
that would have made the fallback unnecessary. And it's telling that the
agent had to relearn "just ask the schema" twice in one conversation
(once for `orders`, once for `products`) instead of internalizing it after
the first success.

That's not a bug in the agent's reasoning. It's a gap in what it was told.
And it's exactly the gap the two exercises in `exercise_sql_agent.md` are
aimed at: the **linting** exercise matters because an agent already this
willing to throw speculative SQL at the database needs a code-level backstop,
not just a prompt-level rule, in case something speculative isn't harmless.
The **caching** exercise matters because this entire nine-call detour is
*identical* every single time someone asks a revenue question — cache the
real SQL once, and every future "most revenue" (or close paraphrase) skips
straight to the one query that actually works.

If you want to test that theory without building either exercise yet, there's
a one-line experiment: paste the real schema into `SYSTEM_PROMPT` and ask
"most revenue" again. Watch the story compress from nine tool calls to one.

---

## Graph shape

Underneath the story, this is the standard `create_react_agent` graph — the
same shape running *inside* each individual worker in the retail supervisor
notebook, just not wrapped in a supervisor here. **Solid** edges are
unconditional (a tool call always returns to the agent); **dotted** edges
are the agent's own conditional choice each turn — call the tool again, or
stop.

```mermaid
%%{init: {'flowchart': {'curve': 'linear'}}}%%
graph TD;
	__start__([<p>__start__</p>]):::first
	agent(agent)
	tools(tools)
	__end__([<p>__end__</p>]):::last
	__start__ --> agent;
	tools --> agent;
	agent -.-> tools;
	agent -.-> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:black
```

Don't take the diagram above on faith — regenerate it from the real graph
(drop this into a REPL after `from SQL_Agent import agent_executor`, or add
a throwaway cell if you move this into a notebook):

```python
print(agent_executor.get_graph().draw_mermaid())
```

## Three things worth remembering from this trace

1. **A missing schema is a hidden tax, not a hidden savings.** Skipping it
   up front doesn't mean spending zero tokens on it — it means paying for
   it later, one failed guess at a time, nine calls instead of one.
2. **The fallback works, but the agent doesn't generalize it mid-conversation.**
   It rediscovered "ask `PRAGMA table_info` instead of guessing" twice —
   once for `orders`, once again for `products` — rather than adopting it as
   a standing habit for the rest of the conversation.
3. **A column that looks right can be exactly the wrong one.**
   `products.Revenue` was sitting right there, formatted like a trap, and
   the agent only avoided it by already having a working answer from
   `orders`. A different phrasing of the same question might not be so lucky.
