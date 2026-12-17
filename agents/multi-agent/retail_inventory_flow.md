# Case Study: Retail Inventory Supervisor

Companion to `retail_inventory_supervisor.ipynb`. This walks through exactly
what happens — which function gets called, with what arguments, returning
what data — for each of the notebook's three demo SKUs. Read this before
running the Demo cells.

## The scenario

A retail buyer wants a one-line answer for any SKU: *"what's going on with
this product, and what should we do about it?"* Behind that one line, four
LLM-backed nodes cooperate:

| Node | Role | Tools |
|---|---|---|
| `supervisor` | Decides which single remedy (if any) applies. Never does the work itself. | none — only the `transfer_to_*` handoff tools LangGraph adds automatically |
| `inventory_agent` | Read-only sensor. | `check_inventory(sku)` |
| `procurement_agent` | Reorders understocked SKUs. | `check_supplier_lead_time(sku)`, `place_order(sku, quantity)` |
| `markdown_agent` | Discounts overstocked/aging SKUs. | `recommend_markdown(sku, days_on_shelf, stock_level)`, `apply_markdown(sku, discount_pct)` |

The mock "backend" (`INVENTORY_DB`, `SUPPLIER_DB`, `PRICING_DB`) has exactly
three SKUs, each engineered to trigger a different branch:

| SKU | stock_level | days_on_shelf | supplier available? | price |
|---|---|---|---|---|
| `RN-4412` (running shoe) | 6 | 5 | yes (`SUP-101`, 4-day lead) | $79.99 |
| `TS-2201` (t-shirt) | 240 | 52 | yes (`SUP-204`, 10-day lead) | $19.99 |
| `JK-8890` (jacket) | 40 | 18 | **no** (`SUP-330`) | $129.99 |

---

## Case Study A — `RN-4412`: understocked → procurement

**User asks:** *"SKU RN-4412 — what's the status and what should we do about it?"*

1. **`__start__` → `supervisor`.** The message lands at the supervisor. Its
   system prompt tells it to always check inventory first, so it emits a tool
   call: `transfer_to_inventory_agent()`.
2. **`inventory_agent` runs.** It calls its one tool:
   ```
   check_inventory(sku="RN-4412")
   → {"sku": "RN-4412", "stock_level": 6, "days_on_shelf": 5}
   ```
   It reports this back in plain text, then calls `transfer_back_to_supervisor()`.
3. **`supervisor` applies its routing rule** to `stock_level=6, days_on_shelf=5`:
   - stock is LOW (well under the "~20 units" threshold in its prompt)
   - product is NOT aging
   - → this matches the *procurement* branch, so it calls
     `transfer_to_procurement_agent()`.
4. **`procurement_agent` runs its check-then-act sequence.** Its prompt
   forbids calling `place_order` before `check_supplier_lead_time`:
   ```
   check_supplier_lead_time(sku="RN-4412")
   → {"sku": "RN-4412", "supplier_id": "SUP-101", "lead_time_days": 4, "available": True}
   ```
   Supplier is available, so it proceeds:
   ```
   place_order(sku="RN-4412", quantity=<agent's judgment, e.g. ~94 to round stock up to ~100>)
   → {"po_number": "PO-1001", "sku": "RN-4412", "quantity": ..., "supplier_id": "SUP-101",
      "eta_days": 4, "status": "Placed"}
   ```
   This is the one number in the whole trace the LLM actually **decides**
   rather than looks up — `place_order`'s quantity isn't ruled by code the
   way `recommend_markdown`'s discount is. Check `PURCHASE_ORDER_LOG` after
   running to see what it picked.
   `procurement_agent` then calls `transfer_back_to_supervisor()`.
5. **`supervisor` → `__end__`.** With the PO placed, the supervisor writes the
   final summary (stock was low, reordered N units from SUP-101, ETA 4 days)
   and the graph ends.

**Side effect:** `PURCHASE_ORDER_LOG` gains one entry; `INVENTORY_DB` and
`PRICING_DB` are untouched (this demo only reorders, it doesn't touch price).

---

## Case Study B — `TS-2201`: overstocked & aging → markdown

**User asks:** *"SKU TS-2201 — what's the status and what should we do about it?"*

1. **`supervisor` → `inventory_agent`**, same as Case A.
2. **`inventory_agent` calls `check_inventory`:**
   ```
   check_inventory(sku="TS-2201")
   → {"sku": "TS-2201", "stock_level": 240, "days_on_shelf": 52}
   ```
3. **`supervisor` applies its routing rule** to `stock_level=240, days_on_shelf=52`:
   stock is HIGH and the product has been sitting a long time → this matches
   the *markdown* branch, so it calls `transfer_to_markdown_agent()`.
4. **`markdown_agent` runs check-then-act.** `recommend_markdown` is plain
   deterministic Python, not an LLM guess:
   ```python
   recommend_markdown(sku="TS-2201", days_on_shelf=52, stock_level=240)
   # days_on_shelf > 45 and stock_level > 150  →  True
   → {"sku": "TS-2201", "recommended_discount_pct": 30,
      "reasoning": "30% markdown recommended given 52 days on shelf and 240 units remaining."}
   ```
   Since the recommendation is `> 0`, the agent proceeds to apply it:
   ```python
   apply_markdown(sku="TS-2201", discount_pct=30)
   # original_price = 19.99 → new_price = round(19.99 * 0.70, 2) = 13.99
   → {"sku": "TS-2201", "original_price": 19.99, "discount_pct": 30,
      "new_price": 13.99, "status": "Applied"}
   ```
   `markdown_agent` calls `transfer_back_to_supervisor()`.
5. **`supervisor` → `__end__`** with a summary: overstocked and aging, applied
   a 30% markdown, new price $13.99.

**Side effect:** `MARKDOWN_LOG` gains one entry; `PRICING_DB["TS-2201"]`
changes from `19.99` → `13.99`. This is deterministic — run it any number of
times and you'll always get exactly 30% / $13.99, because the discount comes
from `recommend_markdown`'s if/elif ladder, not from the model.

---

## Case Study C — `JK-8890`: healthy → no action

**User asks:** *"SKU JK-8890 — what's the status and what should we do about it?"*

1. **`supervisor` → `inventory_agent`**, same pattern.
2. **`inventory_agent` calls `check_inventory`:**
   ```
   check_inventory(sku="JK-8890")
   → {"sku": "JK-8890", "stock_level": 40, "days_on_shelf": 18}
   ```
3. **`supervisor` applies its routing rule** to `stock_level=40, days_on_shelf=18`:
   - not LOW enough for procurement (40 is well above the ~20 threshold)
   - not HIGH-and-aging enough for markdown (`recommend_markdown` itself
     would compute `discount_pct=0` here: `18 > 14 and 40 > 50` is **false**,
     since stock is only 40, not over 50)
   - → neither branch matches, so the supervisor delegates to **no one** and
     answers directly: stock is healthy, no action needed.
4. **`supervisor` → `__end__`** immediately — no other node was ever invoked.

**Bonus check built into this demo:** `JK-8890`'s supplier (`SUP-330`) is
marked `"available": False`. Since the supervisor correctly never calls
`procurement_agent` here, that unavailable supplier is never even hit — proof
the routing rule works, not just proof the supplier check works.

**Side effect:** none. All three logs/tables are untouched by this SKU.

---

## A failure mode worth knowing about

The handoff between `supervisor` and a worker agent only happens when the
supervisor emits an actual `transfer_to_<agent>` **tool call**. If the model
instead narrates its intent in plain text — e.g. *"I will delegate this to
the procurement agent... I'll proceed with that now."* — with no tool call
attached, the graph has nothing to route on and simply ends. From the
outside this looks identical to Case Study A right up until the last step,
except `PURCHASE_ORDER_LOG` stays empty. If a demo's log check comes back
empty when you expected an entry, this is the first thing to suspect — check
that the `supervisor` prompt explicitly forbids narrating instead of calling
the tool.

## Verifying the trace yourself

After running all three Demo cells, the "Check the logs" cell should show:

```python
print("Purchase orders placed:", PURCHASE_ORDER_LOG)   # 1 entry, from RN-4412
print("Markdowns applied:", MARKDOWN_LOG)               # 1 entry, from TS-2201 → 30% / $13.99
print("Current prices:", PRICING_DB)                    # TS-2201 now 13.99, others unchanged
```

## Graph shape

**Solid** edges are the graph's unconditional edges (an agent always hands
back to the supervisor when it's done); **dotted** edges are the supervisor's
conditional routing decision (which single agent to call next, or finish).

```mermaid
%%{init: {'flowchart': {'curve': 'linear'}}}%%
graph TD;
	__start__([<p>__start__</p>]):::first
	supervisor(supervisor)
	inventory_agent(inventory_agent)
	procurement_agent(procurement_agent)
	markdown_agent(markdown_agent)
	__end__([<p>__end__</p>]):::last
	__start__ --> supervisor;
	inventory_agent --> supervisor;
	procurement_agent --> supervisor;
	markdown_agent --> supervisor;
	supervisor -.-> inventory_agent;
	supervisor -.-> procurement_agent;
	supervisor -.-> markdown_agent;
	supervisor -.-> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:black
```

Don't take the diagram above on faith — regenerate it straight from the
compiled graph in the notebook and compare:

```python
print(supervisor.get_graph().draw_mermaid())
```

## Takeaways

1. **One sensor, two actuators.** `inventory_agent` only ever reads; the other
   two agents are the only nodes allowed to mutate state.
2. **Check-then-act is a prompt-level guardrail, not a graph-level one.**
   Nothing in the graph physically stops `procurement_agent` from calling
   `place_order` first — it's the agent's own system prompt that enforces the
   order. That's weaker than a code-level constraint, and worth noticing.
3. **Deterministic vs. judgment-based actions.** `recommend_markdown`'s
   discount is pure Python — reproducible every run. `place_order`'s quantity
   is an LLM judgment call — it can vary between runs. Know which of your
   agent's outputs are which before you trust them in production.
4. **Delegation requires a tool call, not a sentence.** A supervisor that
   *describes* delegating without *calling* the transfer tool silently does
   nothing — always verify against the side-effect logs, not just the
   printed narrative.
