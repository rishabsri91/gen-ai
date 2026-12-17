# Exercise: Add a Ticket Tracker to the Support Agent

## What you'll build

Right now the support agent handles customer requests — but nothing gets recorded. A customer could call in, get a refund, and there'd be no trace of it.

Your task is to build a **Ticket Tracker** — a new FastAPI backend that logs every customer interaction as a support ticket. The agent should automatically create a ticket whenever it takes an action or resolves a customer issue.

---

## What's already there

| Service | Port | What it does |
|---|---|---|
| `orders_backend.py` | 8000 | Get / cancel / refund orders |
| `rag_backend.py` | 8001 | Answer policy questions via RAG |
| `support-agent.py` | — | The LangGraph agent that calls both services |

You'll add a third service:

| Service | Port | What it does |
|---|---|---|
| `ticket_backend.py` | 8002 | Log and retrieve support tickets |

---

## Step 1 — Build `ticket_backend.py`

Create a new file `ticket_backend.py` in this folder. It should be a FastAPI app running on port **8002**.

### Data model

Each ticket should store:

| Field | Type | Description |
|---|---|---|
| `case_id` | string | Auto-generated, e.g. `CASE-001`, `CASE-002` |
| `order_id` | string | The order involved (can be `"N/A"` if no order) |
| `issue_type` | string | e.g. `"refund"`, `"cancellation"`, `"policy_question"`, `"other"` |
| `summary` | string | A short description of what the customer asked and what was done |
| `status` | string | `"open"` or `"resolved"` |
| `created_at` | string | Timestamp when the ticket was created |

Store tickets in a local **JSON file** (`tickets.json` in the same folder). Load it on startup, append to it on every new ticket, and write it back to disk. No database needed.

### Endpoints to implement

**`POST /ticket`**
- Accepts `order_id`, `issue_type`, `summary` in the request body
- Auto-generates a `case_id` (e.g. increment a counter: `CASE-001`, `CASE-002`)
- Sets `status` to `"open"` and `created_at` to the current timestamp
- Returns the full ticket including the generated `case_id`

**`GET /tickets`**
- Returns a list of all tickets logged so far

**`GET /ticket/{case_id}`**
- Returns a single ticket by its `case_id`
- Returns 404 if not found

**`GET /`**
- Health check — returns how many tickets are stored

---

## Step 2 — Add a tool to `support-agent.py`

Add a new tool called `create_support_ticket` that calls your new backend:

```python
@tool
def create_support_ticket(order_id: str, issue_type: str, summary: str) -> str:
    """
    Logs a support ticket for the current customer interaction.
    Call this tool after resolving any customer issue or taking any action.
    - order_id: the order involved, or "N/A" if not order-related
    - issue_type: one of "refund", "cancellation", "policy_question", "other"
    - summary: a short description of what the customer asked and what was done
    """
    # TODO: make a POST request to http://localhost:8002/ticket
    # and return the case_id from the response
```

### Update the system prompt

Add an instruction to `SYSTEM_PROMPT` telling the agent **when** to create a ticket. For example:

> After completing any action for a customer (cancellation, refund, answering a policy question), always call `create_support_ticket` to log the interaction. Never skip this step.

### Register the tool

Add `create_support_ticket` to the `tools` list:

```python
tools = [get_order_details, cancel_order, issue_refund_order, answer_query, create_support_ticket]
```

---

## Step 3 — Run all four services

You'll need **four terminals**:

```bash
# Terminal 1
uvicorn orders_backend:app --reload --port 8000

# Terminal 2
uvicorn rag_backend:app --reload --port 8001

# Terminal 3
uvicorn ticket_backend:app --reload --port 8002

# Terminal 4
python3 support-agent.py
```

---

## Step 4 — Test it

Try these conversations and then check `http://localhost:8002/tickets` to confirm tickets were created:

| Say this to the agent | Expected ticket |
|---|---|
| `Cancel order 99` | `issue_type: "cancellation"` |
| `Issue a refund for order 55` | `issue_type: "refund"` |
| `What is the return policy?` | `issue_type: "policy_question"` |

---

## Stretch goals

1. **Close a ticket** — Add a `PATCH /ticket/{case_id}` endpoint that updates the `status` to `"resolved"`. Add a `close_ticket` tool so the agent can mark a ticket resolved when the customer says they're satisfied.

2. **Surface the case ID** — Make the agent always mention the case ID in its final reply, e.g. *"Your refund has been initiated. Your case ID is CASE-003 for reference."*
