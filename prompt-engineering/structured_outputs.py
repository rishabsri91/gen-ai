"""
Structured Outputs
==================
Demonstrates how to guide models to return valid, structured JSON using
Pydantic models and OpenAI's response_format / .parse() API.

Examples covered:
  1. Calendar event extraction
  2. Chain-of-thought math tutoring
  3. Reviews → pros / cons
  4. Product catalog extraction
  5. POS / app log parsing
  6. Receipt image → structured JSON (two-pass: vision + parse)

Run:
  cd prompt-engineering
  Install libraries
    pip3 install --upgrade openai pydantic httpx
    # pip install openai pydantic httpx OR pip3 install openai pydantic httpx
  python structured_outputs.py OR python3 structured_outputs.py
"""

import base64
import json
import os
import ssl
import textwrap
from pathlib import Path
from typing import List, Literal, Optional

import httpx
from dotenv import load_dotenv
from openai import AzureOpenAI

# ─── 0) SETUP ────────────────────────────────────────────────────────────────

GATEWAY_URL = "https://<your-llm-gateway-endpoint>"
WMT_CA_PATH = "ca-bundle.crt"
MODEL       = "gpt-4o"

load_dotenv(Path(__file__).with_name(".env"))


def get_api_key() -> str:
    api_key = os.getenv("ELEMENT_API_KEY")
    if not api_key:
        raise RuntimeError("ELEMENT_API_KEY is not set. Add it to prompt-engineering/.env or your environment.")
    return api_key


def build_client(api_key: str) -> AzureOpenAI:
    # If you are using ServiceRegistry - adjust the headers accordingly
    headers = {
        "X-Api-Key": api_key,
        "Content-Type": "application/json",
    }
    # Create an SSL context using the provided CA bundle
    # Build a custom client with Walmart CAs and Headers built into it
    context = ssl.create_default_context()
    context.load_verify_locations(WMT_CA_PATH)
    http_client = httpx.Client(verify=context, headers=headers)

    # Initialize the Azure OpenAI client
    return AzureOpenAI(
        api_key=api_key,
        http_client=http_client,
        azure_endpoint=GATEWAY_URL,
        azure_deployment="gpt-4o-mini@2024-07-18",
        api_version="2024-10-21",
    )


def section(title: str) -> None:
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print("=" * 60)


def pp_json(obj) -> None:
    """Pretty-print a Pydantic model as JSON."""
    print(json.dumps(obj.model_dump(), indent=2, default=str))


# ─── 1) CALENDAR EVENT EXTRACTION ────────────────────────────────────────────
# Turn free-form text about plans into a structured calendar event
# with name, date, and participants.

def example_1_calendar_event(client: AzureOpenAI) -> None:
    section("1) Calendar Event Extraction")
    from pydantic import BaseModel

    # Define a structured schema for events using Pydantic.
    # This enforces that every event has:
    # - event_name (string)
    # - date (string, e.g. "Saturday" or "2025-08-31")
    # - participants (list of strings)
    class CalendarEvent(BaseModel):
        participants: str
        date: str
        event: str

    # Ask the model to extract event info from a natural language sentence.
    # Because we pass response_format=CalendarEvent, the model must return JSON
    # that matches the schema, and Pydantic will validate it.
    response = client.beta.chat.completions.parse(
        model=MODEL,
        messages=[
            {"role": "system", "content": "Extract the event information"},
            {"role": "user",   "content": "Bruce and Arthur are going to a boxing match on Saturday."},
        ],
        response_format=CalendarEvent,
    )

    # The parsed, schema-validated object is accessible here.
    event = response.choices[0].message.parsed
    print(response)
    print(event)




# ─── 2) STRUCTURED OUTPUTS FOR CHAIN-OF-THOUGHT MATH TUTORING ────────────────
# Capture step-by-step reasoning and a final answer in a structured format
# instead of free text.

def example_2_math_reasoning(client: AzureOpenAI) -> None:
    section("2) Chain-of-Thought Math Tutoring")
    from pydantic import BaseModel

    # Define a schema for one step in the solution
    class Step(BaseModel):
        explanation: str   # plain-language reasoning for this step
        output: str        # the numeric or algebraic result of this step

    # Define a schema for the full reasoning process
    class MathReasoning(BaseModel):
        steps: list[Step]   # ordered list of reasoning steps
        final_answer: str   # final solution at the end

    # Ask the model to act like a math tutor and guide through the solution
    response = client.beta.chat.completions.parse(
        model=MODEL,
        temperature=0,
        messages=[
            {"role": "system",
             "content": "You are a helpful math tutor. Guide the user through the solution step by step."},
            {"role": "user", "content": "how can I solve 8x + 7 = -23"},
        ],
        response_format=MathReasoning,
    )

    # The structured reasoning object returned by the model
    math_reasoning = response.choices[0].message.parsed
    print(math_reasoning)


# ─── 3) REVIEWS → PROS / CONS ─────────────────────────────────────────────────
# Turn free-form customer feedback into a structured list of pros and cons.

def example_3_pros_cons(client: AzureOpenAI) -> None:
    section("3) Reviews → Pros / Cons")
    from pydantic import BaseModel

    # Define a schema for structured sentiment extraction
    class Highlights(BaseModel):
        positives: List[str]   # positive aspects
        negatives: List[str]   # negative aspects

    # Example customer review (unstructured text)
    review = "Delivery was late, but the shoes fit well and are not very comfortable. price is too high. delivery person was rude. color was good. "

    # Ask the model to extract pros and cons into the schema
    resp = client.beta.chat.completions.parse(
        model=MODEL,
        messages=[{
            "role": "user",
            "content": f"Extract highlights from the review.\n\nReview: {review}",
        }],
        temperature=0,
        response_format=Highlights,
    )

    # The structured object with pros/cons lists
    data = resp.choices[0].message.parsed
    print(data)


# ─── 4) CATALOG EXTRACTION (brand / model / price …) ─────────────────────────
# Extracting structured product data from unstructured description.

def example_4_catalog_extraction(client: AzureOpenAI) -> None:
    section("4) Catalog Extraction (brand / model / price …)")
    from pydantic import BaseModel

    # Define a schema for catalog entries
    class CatalogEntry(BaseModel):
        brand: str
        model: str
        storage: Optional[str] = None   # optional if not mentioned
        color: Optional[str] = None     # optional if not mentioned
        price: float

    # Example product description (unstructured text)
    desc = textwrap.dedent("""\
        Apple iPhone 14 Pro Max – 256GB, Space Black

        Experience power, elegance, and cutting-edge technology with the iPhone 14 Pro Max.
        Finished in a sleek Space Black, this flagship device combines premium design with
        uncompromising performance.

        256GB storage ensures plenty of space for photos, apps, and 4K videos.

        Powered by Apple's advanced A16 Bionic chip, it delivers lightning-fast speed and
        smooth multitasking. The Super Retina XDR display with ProMotion brings vibrant colors
        and ultra-fluid visuals. Capture stunning detail in any light with the 48MP
        triple-camera system and cinematic video modes.

        Built with iOS features like Dynamic Island, Always-On display, and enhanced security.

        Whether for work, creativity, or play, the iPhone 14 Pro Max is designed to keep up
        with your life — all for $1299.
    """)

    # Ask the model to extract structured catalog fields
    resp2 = client.beta.chat.completions.parse(
        model=MODEL,
        messages=[{"role": "user", "content": f"Extract catalog fields from:\n{desc}."}],
        temperature=0,
        response_format=CatalogEntry,
    )

    # The structured object with product attributes
    entry = resp2.choices[0].message.parsed
    print(entry)


# ─── 5) POS / APP LOG PARSING ─────────────────────────────────────────────────
# Convert raw log lines into structured records with severity, error codes,
# and metadata — or flag as refusal if unparseable.

def example_5_log_parsing(client: AzureOpenAI) -> None:
    section("5) POS / App Log Parsing")
    from pydantic import BaseModel

    # Define a schema for structured log records
    class LogRecord(BaseModel):
        timestamp: str
        severity: Literal["low", "medium", "high", "critical"]   # mapped from INFO/WARN/ERROR/FATAL
        error_code: str
        endpoint: Optional[str] = None
        user_id: Optional[str] = None
        register_id: Optional[str] = None
        message: str
        tags: List[str] = []     # extracted keywords
        status: Literal["success", "refusal"]  # "refusal" if parsing fails

    # Example log lines
    log_line  = "[2025-03-01 14:22:33] ERROR 502: Gateway timeout on /orders/checkout user=abc123 register=12"
    log_line1 = "2025-03-01T07:10:05Z WARN 429 Too many requests"
    log_line2 = "<<<garbled>>> ### %% no time no code /???"

    # Instruction prompt to the model
    instruction = (
        f"Parse the log into JSON. "
        f"If unparsable/unsafe, set status='refusal' and keep only message with reason. "
        f"Return JSON only.\n\nLog: {log_line}"
    )

    # Ask the model to parse the log into a LogRecord schema
    resp3 = client.beta.chat.completions.parse(
        model=MODEL,
        messages=[{"role": "user", "content": instruction}],
        temperature=0,
        response_format=LogRecord,
    )

    # Structured object with parsed log record (or refusal)
    record = resp3.choices[0].message.parsed
    print(record)


# ─── 6) RECEIPT → STRUCTURED JSON ────────────────────────────────────────────
# Use a vision call with a Pydantic schema to extract receipt fields directly.

def example_6_receipt_to_json(client: AzureOpenAI,
                               local_image_path: str = "assets/receipt_1.jpeg") -> None:
    section("6) Receipt → Structured JSON")
    from pydantic import BaseModel

    class ReceiptItem(BaseModel):
        name: str
        quantity: float
        unit_price: float
        line_total: float

    class Receipt(BaseModel):
        store_name: str
        store_city: str
        store_state: str
        date: str
        items: List[ReceiptItem]
        total: float

    print(f"File: {local_image_path}\n")

    try:
        # ── Single pass — Vision + structured output ──────────────────────────
        with open(local_image_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")
        data_url = f"data:image/jpeg;base64,{b64}"

        response = client.beta.chat.completions.parse(
            model=MODEL,
            temperature=0,
            messages=[{
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "Extract all visible receipt details directly into the provided "
                            "schema. Use null only when a field is not visible, and do not "
                            "invent values."
                        ),
                    },
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }],
            response_format=Receipt,
        )

        receipt = response.choices[0].message.parsed
        print("Structured output:")
        print(json.dumps(receipt.model_dump(), indent=2, default=str))

    except FileNotFoundError:
        print(f"⚠️  Set local_image_path to a real image before running. (Got: {local_image_path!r})")


# ─── MAIN ────────────────────────────────────────────────────────────────────

def main() -> None:
    api_key = get_api_key()
    client = build_client(api_key)

    #example_1_calendar_event(client)
    #example_2_math_reasoning(client)
    #example_3_pros_cons(client)
    #example_4_catalog_extraction(client)
    #example_5_log_parsing(client)
    example_6_receipt_to_json(client)



if __name__ == "__main__":
    main()
