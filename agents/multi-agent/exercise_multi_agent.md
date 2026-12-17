# Exercises: Retail Inventory Supervisor

Companion to `retail_inventory_supervisor.ipynb` and `retail_inventory_flow.md`.
Both exercises modify `markdown_agent`. The mock data each one needs
(`COST_DB`, `COMPETITOR_PRICE_DB`) is already defined in the notebook, in a
cell right after `MOCK DATA`, marked as exercise-only — you don't need to
invent your own numbers.

---

## Exercise 1 — Floor-price guardrail on `apply_markdown`

**Why:** `recommend_markdown`'s discount is already fully deterministic
(pure Python, no LLM guess). `apply_markdown` isn't protected the same
way — nothing stops a discount from dropping the price below what the item
actually costs. This exercise closes that gap the same way the discount
itself is already closed: in code, not in a prompt.

**Data already in the notebook (`COST_DB`):**

| SKU | price | cost |
|---|---|---|
| `RN-4412` | 79.99 | 45.00 |
| `TS-2201` | 19.99 | 12.00 |
| `JK-8890` | 129.99 | 70.00 |

**Do this:**
1. Modify `apply_markdown(sku, discount_pct)` so that after computing
   `new_price`, it checks `new_price < COST_DB[sku]`.
2. If the floor would be violated, don't reject the markdown — **clamp**
   `new_price` to `COST_DB[sku]` instead (the discount still applies, it's
   just capped at cost), and add a note to the returned dict saying the
   requested discount was capped to protect margin. `PRICING_DB` and
   `MARKDOWN_LOG` still get updated, just with the clamped price.
3. Since the agent's prompt tells it to respond with the results of its
   work, that note in the tool's return value should naturally surface in
   `markdown_agent`'s final message — confirm the agent actually tells the
   user the price was capped at cost, not just the final number.

**Verify:**
- The existing Demo 2 result is unaffected: `TS-2201` at 30% off →
  $13.99, which is still above its $12.00 cost, so it should apply cleanly
  with no cap note.
- Now call `apply_markdown.invoke({"sku": "TS-2201", "discount_pct": 50})`
  directly. $19.99 × 0.50 = $9.995 → **below** the $12.00 cost floor.
  Confirm `new_price` comes back as `12.00` (not `9.99`), `PRICING_DB` and
  `MARKDOWN_LOG` reflect the clamped price, and the returned dict's note
  makes it clear cost, not the requested discount, set the final price.

---

## Exercise 2 — A competitor-price signal for `markdown_agent`

**Why:** today `markdown_agent` only ever looks inward (`days_on_shelf`,
`stock_level`). It has no idea whether the price it's defending is even
competitive. This exercise gives it a second, external signal and forces
you to decide how the two combine.

**Data already in the notebook (`COMPETITOR_PRICE_DB`):**

| SKU | our price | competitor price | gap |
|---|---|---|---|
| `RN-4412` | 79.99 | 74.99 | we're ~6.3% higher |
| `TS-2201` | 19.99 | 15.99 | we're ~20.0% higher |
| `JK-8890` | 129.99 | 134.99 | we're already cheaper |

**Do this:**
1. Add a new tool, `check_competitor_price(sku)`, returning something like:
   ```python
   {"sku": sku, "our_price": ..., "competitor_price": ...,
    "discount_pct_needed_to_match": ...}   # 0 if we're already cheaper/equal
   ```
2. Add it to `markdown_agent`'s tool list.
3. Update `markdown_agent`'s prompt so it calls **both**
   `recommend_markdown` (aging/overstock signal) and
   `check_competitor_price` (pricing signal), then applies **whichever
   discount is larger** before calling `apply_markdown`.

**A design decision you have to make and write down:** do the reconciliation
("take the larger of the two discounts") in code, or leave it to the LLM to
decide in its own reasoning? Doing it in code keeps the whole pipeline
deterministic, like `recommend_markdown` already is. Leaving it to the LLM
reintroduces the same kind of non-determinism `place_order`'s reorder
quantity already has (see `retail_inventory_flow.md`, Case Study A). Pick
one and state which you picked and why.

**Verify:**
- `TS-2201` through the normal Demo 2 flow: `recommend_markdown` says 30%,
  competitor-match needs ~20% → max is still 30%. Outcome is unchanged from
  today — a good sanity check that you didn't break the existing demo.
- `RN-4412` is the interesting case: it's not aging at all, so
  `recommend_markdown` says 0%, but we're priced ~6.3% above the
  competitor, so the competitor signal alone should now trigger a small
  markdown. Note: the **supervisor** currently only routes to
  `markdown_agent` for aging/overstocked SKUs, so it won't send `RN-4412`
  there on its own. To see this case fire, either invoke `markdown_agent`
  directly (`markdown_agent.invoke(...)`, bypassing the supervisor) or, as
  a stretch, update the supervisor's prompt to also delegate to
  `markdown_agent` when a SKU is priced above its competitor.
- This is also where Exercise 1's floor guardrail becomes relevant — check
  that whichever discount wins still respects `COST_DB` on every SKU.
