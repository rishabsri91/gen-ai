# Exercise: Invoice Processing Workflow with LangGraph

## What you'll build

A LangGraph workflow that processes incoming invoices automatically — extracting data, validating it, routing low-value invoices for auto-approval, and pausing for human review on high-value ones.

This mirrors how real accounts payable systems work: small invoices go straight through, large ones need a human sign-off.

---

## Workflow overview

```
Invoice Text
     │
     ▼
extract_invoice_data   ← LLM extracts vendor, amount, line items
     │
     ▼
validate_invoice       ← checks for missing fields, negative amounts, etc.
     │
     ├── invalid ──────────────────► reject_invoice ──► END
     │
     ├── valid + amount > $10,000 ► human_approval ──► approve → process_payment → END
     │                                              └── reject → reject_invoice  → END
     │
     └── valid + amount ≤ $10,000 ──────────────────► process_payment ──► END
```

---

## State schema

Define `InvoiceState` as a `TypedDict` with these fields:

| Field | Type | Description |
|---|---|---|
| `invoice_text` | `str` | Raw invoice text passed in |
| `invoice_id` | `str \| None` | Extracted invoice number |
| `vendor_name` | `str \| None` | Supplier / vendor name |
| `amount` | `float \| None` | Total invoice amount |
| `currency` | `str \| None` | Currency code (e.g. `"USD"`) |
| `line_items` | `list[str] \| None` | List of items or services billed |
| `invoice_date` | `str \| None` | Date on the invoice |
| `validation_errors` | `list[str] \| None` | Any issues found during validation |
| `approval_status` | `str \| None` | `"approved"`, `"rejected"`, or `"pending"` |
| `payment_reference` | `str \| None` | Reference ID generated when payment is queued |

Also define an `InvoiceData` `TypedDict` for the structured LLM output:

```python
class InvoiceData(TypedDict):
    invoice_id: str
    vendor_name: str
    amount: float
    currency: str
    line_items: list[str]
    invoice_date: str
```

---

## Nodes to implement

### 1. `extract_invoice_data`

Use `llm.with_structured_output(InvoiceData)` to extract all fields from `state["invoice_text"]`.

Store each field directly on the state — not as a nested dict.

---

### 2. `validate_invoice`

Check for the following and collect any issues into `validation_errors`:

- `vendor_name` is missing or empty
- `amount` is missing, zero, or negative
- `invoice_date` is missing
- `invoice_id` is missing

If there are no errors, set `validation_errors` to an empty list.

---

### 3. `route_after_validation` (conditional edge function)

This is **not a node** — it's a routing function used with `add_conditional_edges`.

Return:
- `"reject_invoice"` if `validation_errors` is non-empty
- `"human_approval"` if amount > 10,000
- `"process_payment"` otherwise

---

### 4. `human_approval`

Use `interrupt()` to pause and present the reviewer with:
- `invoice_id`, `vendor_name`, `amount`, `currency`
- `line_items`
- A prompt asking them to approve or reject

Resume handling:
- If `approved == True` → go to `"process_payment"`
- If `approved == False` → go to `"reject_invoice"`

---

### 5. `process_payment`

Generate a payment reference (e.g. `PAY_{uuid4()}`), set `approval_status` to `"approved"`, store the reference in `payment_reference`, and print a confirmation.

---

### 6. `reject_invoice`

Set `approval_status` to `"rejected"`. Print the reason (validation errors if any, or "Rejected by reviewer").

---

## Build the graph

```python
builder = StateGraph(InvoiceState)

# Add your nodes here

builder.add_edge(START, "extract_invoice_data")
builder.add_edge("extract_invoice_data", "validate_invoice")

# Use add_conditional_edges for the validation routing step
builder.add_conditional_edges("validate_invoice", route_after_validation)

# human_approval routes via Command — no explicit edge needed from it
builder.add_edge("process_payment", END)
builder.add_edge("reject_invoice", END)

memory = InMemorySaver()
app = builder.compile(checkpointer=memory)
```

---

## Test it

### Test 1 — Auto-approved (small invoice)

```python
invoice_1 = {
    "invoice_text": """
    Invoice #INV-2024-001
    Vendor: Office Supplies Co.
    Date: 2024-03-15
    Items:
      - Printer paper (10 reams) - $45.00
      - Pens and markers - $23.50
    Total: $68.50 USD
    """
}
config = {"configurable": {"thread_id": "inv-001"}}
result = app.invoke(invoice_1, config)
```

Expected: goes straight to `process_payment` with no human pause.

---

### Test 2 — Human approval required (large invoice)

```python
invoice_2 = {
    "invoice_text": """
    Invoice #INV-2024-002
    Vendor: Enterprise Software Ltd.
    Date: 2024-03-16
    Items:
      - Annual software license - $15,000.00
      - Implementation support - $3,500.00
    Total: $18,500.00 USD
    """
}
config = {"configurable": {"thread_id": "inv-002"}}
result = app.invoke(invoice_2, config)
```

Expected: pauses at `human_approval`. Resume with:

```python
from langgraph.types import Command

# Approve
app.invoke(Command(resume={"approved": True}), config)

# Or reject
app.invoke(Command(resume={"approved": False}), config)
```

---

### Test 3 — Validation failure (missing fields)

```python
invoice_3 = {
    "invoice_text": "Please pay us $500 for some stuff. Thanks."
}
config = {"configurable": {"thread_id": "inv-003"}}
result = app.invoke(invoice_3, config)
```

Expected: goes to `reject_invoice` with validation errors listed.

---

## Stretch goals

1. **Batch processing** — Loop over a list of invoice strings (like the email batch in `email_agent.py`). Collect ones that need approval and handle them in a review loop at the end.

2. **Duplicate detection** — Keep a set of seen `invoice_id` values. If the same ID appears twice, add `"Duplicate invoice ID"` to `validation_errors`.

3. **Department routing** — Add a `department` field and a `classify_department` node that uses the LLM to assign the invoice to `"IT"`, `"HR"`, `"Operations"`, or `"Finance"` based on the line items.

4. **Approval threshold by department** — Instead of a single $10,000 threshold, use different limits per department (e.g. IT: $5,000, Operations: $20,000).

5. **Visualise the graph** — Save the workflow diagram using `app.get_graph().draw_mermaid_png()` and open it (same pattern as `email_agent.py`).
