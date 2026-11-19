# Prompt Engineering — Hands-On Examples & Exercises

Practical Python scripts covering core LLM prompting techniques through
Walmart's **Element LLM Gateway**. Each file is self-contained and runnable.

---

## Prerequisites

### 1. Element API Key
Obtain your key from **PassPass** and add it to a local `.env` file:

```bash
cp .env.example .env
```

Set `ELEMENT_API_KEY` in `.env`. The `.env` file is loaded locally and is never
logged or stored by the scripts.

### 2. CA Bundle
Walmart's internal network requires a custom CA certificate. Make sure
`ca-bundle.crt` is present in this folder before running any script.

### 3. Install dependencies

```bash
# Using Walmart's internal PyPI mirror (recommended on corp network)
pip3 install \
             --cert ca-bundle.crt \
             -r requirements.txt

# Or, using public PyPI
pip3 install --cert ca-bundle.crt -r requirements.txt
```

---

## Scripts

### `prompting_basics.py`
Covers the foundational prompting patterns through end-to-end demos:

| Demo | Technique |
|------|-----------|
| 1 | Role Prompting |
| 2 | Zero-Shot Prompting |
| 3 | Few-Shot Prompting |
| 4 | Chain-of-Thought |
| 5 | Few-Shot Chain-of-Thought |
| 6 | Zero-Shot Chain-of-Thought |
| 7 | Prompt Chaining (multi-step) |
| 8 | System Prompts (same prompt, different tone) |
| 9 | Playground |

```bash
python3 prompting_basics.py
```

---

### `prompt_engineering_exercises.py`
Six hands-on exercises to practise the techniques from `prompting_basics.py`.
Fill in the empty prompt strings and run to see the results.

| Exercise | Topic |
|----------|-------|
| 1 | Be Clear, Direct, and Specific |
| 2 | Avoid Impreciseness |
| 3 | Zero-Shot vs Few-Shot Prompting |
| 4 | Role Prompting |
| 5 | Chain of Thought |
| 6 | Prompt Chaining |

```bash
python3 prompt_engineering_exercises.py
```

---

### `structured_outputs.py`
Demonstrates how to guide models to return valid, structured JSON using
**Pydantic models** and OpenAI's `.parse()` API.

| Example | Topic |
|---------|-------|
| 1 | Calendar Event Extraction |
| 2 | Chain-of-Thought Math Tutoring |
| 3 | Reviews → Pros / Cons |
| 4 | Product Catalog Extraction |
| 5 | POS / App Log Parsing |
| 6 | Receipt Image → Structured JSON (single-pass vision + schema) |

| Exercise | Topic |
|----------|-------|
| 1 | Pros/Cons with Sarcasm |
| 2 | Catalog Parsing with Missing Info |
| 3 | Log Parsing with Mixed Severities |
| 4 | GST Invoice → Structured Output (single-pass vision + schema) |
| 5 | Design Your Own Structured Scenario |

```bash
python3 structured_outputs.py
```

The structured-output exercises are in a separate script:

```bash
python3 structured_outputs_exercises.py
```

---

### `multimodal_prompting.py`
Shows how to pass images (URLs and local files) to vision models and
extract structured information from them.

| Example | Topic |
|---------|-------|
| 1 | Scene Description (image URL) |
| 2 | Receipt Extraction (local JPEG) |
| 3 | Product Label Extraction (local JPEG) |
| 4 | Before / After Shelf Comparison (two local PNGs) |

| Exercise | Topic |
|----------|-------|
| 1 | Chart Analysis — Dual Audience |
| 2 | GST Invoice Extraction |
| 3 | Design Your Own Multimodal Scenario |

Sample images are included in the `assets/` folder.

```bash
python3 multimodal_prompting.py
```

The multimodal exercises are in a separate script:

```bash
python3 multimodal_prompting_exercises.py
```

---

### `function_tool_calling.py`
Demonstrates how to connect LLMs to external tools and APIs using
OpenAI's tool-calling interface.

| Example | Topic |
|---------|-------|
| 1 | Defining and using a simple tool |
| 2 | Handling a tool call with a dummy function |
| 3 | Parallel tool calls (compare two cities) |
| 4 | Real API — Open-Meteo weather |
| 5 | Multiple tools — dummy weather + dummy FX |
| 6 | Multiple tools — real weather + real FX |
| 7 | Retail example — order status + stock lookup |
| 8 | Generic sequential tool-calling agent loop |

```bash
python3 function_tool_calling.py
```

---

### `agent_tool_calling.py`
Demonstrates an agent loop that repeatedly calls tools, executes their results,
and continues until the model produces a final answer.

| Example | Topic |
|---------|-------|
| 1 | Weather and currency tools |
| 2 | Retail order, inventory, fulfillment, and procurement tools |

```bash
python3 agent_tool_calling.py
```

---

### `exercise_tool_calling_store_operations.py`
Hands-on tool-calling exercise focused on a retail store operations scenario.
Extend the provided tool stubs and prompts to complete each task.

```bash
python3 exercise_tool_calling_store_operations.py
```

---

## Assets

The `assets/` folder contains sample images used by the multimodal scripts:

| File | Used by |
|------|---------|
| `receipt_1.jpeg` – `receipt_4.jpeg` | Structured outputs, multimodal examples |
| `product_label.jpg` | Multimodal example 3 |
| `shelf_before.png`, `shelf_after.png` | Multimodal example 4 |
| `Committed-Monthly-Recurring-Revenue-Chart.webp` | Multimodal exercise 1 |
| `GST_Invoice.png` | Multimodal exercise 2, Structured outputs exercise 4 |

---

## Gateway Reference

All scripts connect to:

```
https://<your-llm-gateway-endpoint>
```

Models used: `gpt-4o`, `gpt-4o-mini`
Auth header: `X-Api-Key` (your Element API key)
