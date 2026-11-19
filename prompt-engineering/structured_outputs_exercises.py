"""
Structured Outputs — Exercises
==============================
Hands-on exercises for structured JSON extraction with Pydantic and the
OpenAI response_format / .parse() API.

Run:
  cd prompt-engineering
  python structured_outputs_exercises.py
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


# ─── EXERCISES ────────────────────────────────────────────────────────────────

def exercise_1_sarcasm(client: AzureOpenAI) -> None:
    """
    Exercise 1: Pros/Cons with Sarcasm
    Review: "Awesome, the phone died in two days. At least it's a paperweight now."
    - Extract pros and cons as lists.
    - Does the model correctly treat sarcasm as negative instead of positive?
    """
    section("Exercise 1: Pros/Cons with Sarcasm")
    from pydantic import BaseModel

    class ProsCons(BaseModel):
        pros: List[str]
        cons: List[str]

    review = "Awesome, the phone died in two days. At least it's a paperweight now."

    prompt = ""  # TODO: Write a prompt to extract pros and cons from the review above

    resp = client.beta.chat.completions.parse(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        response_format=ProsCons,
    )
    print(resp.choices[0].message.parsed)


def exercise_2_missing_price(client: AzureOpenAI) -> None:
    """
    Exercise 2: Catalog Parsing with Missing Info
    Description has no price — observe whether the model invents one,
    leaves it empty, or defaults to zero.
    - Extract: brand, model, storage, color, price.
    """
    section("Exercise 2: Catalog Parsing with Missing Info")
    from pydantic import BaseModel

    class CatalogEntry(BaseModel):
        brand: str
        model: str
        storage: Optional[str] = None
        color: Optional[str] = None
        price: float

    desc = (
        "Samsung Galaxy S22 Ultra – 256GB, Phantom Black. "
        "A premium smartphone with pro-grade cameras and S Pen."
    )

    prompt = ""  # TODO: Write a prompt to extract catalog fields from the description above

    resp = client.beta.chat.completions.parse(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        response_format=CatalogEntry,
    )
    print(resp.choices[0].message.parsed)


def exercise_3_mixed_log_severities(client: AzureOpenAI) -> None:
    """
    Exercise 3: Log Parsing with Mixed Severities
    - First, parse the logs with a basic prompt and observe the results.
    - Then improve the prompt by explicitly including the severity mapping:
        INFO/DEBUG → low | WARN → medium | ERROR → high | CRITICAL → critical
    """
    section("Exercise 3: Log Parsing with Mixed Severities")
    from pydantic import BaseModel

    class LogRecord(BaseModel):
        timestamp: str
        severity: Literal["low", "medium", "high", "critical"]
        error_code: str
        endpoint: Optional[str] = None
        user_id: Optional[str] = None
        register_id: Optional[str] = None
        message: str
        tags: List[str] = []
        status: Literal["success", "refusal"]

    logs = [
        "2025-03-01T07:10:05Z INFO User 123 logged in",
        "2025-03-01T07:12:44Z WARN Disk space at 85% on server-7",
        "2025-03-01T07:15:10Z ERROR 502 Gateway timeout on /orders/checkout",
        "2025-03-01T07:16:22Z CRITICAL Database connection lost on cluster-2",
        "2025-03-01T07:18:01Z DEBUG Cache refreshed for /products/12345",
    ]

    for log_line in logs:
        instruction = ""  # TODO: Write a prompt that parses the log_line into a LogRecord.
                          #       Include the severity mapping explicitly so the model
                          #       maps INFO/DEBUG→low, WARN→medium, ERROR→high, CRITICAL→critical.
                          #       Handle unparsable lines by setting status='refusal'.

        resp = client.beta.chat.completions.parse(
            model=MODEL,
            messages=[{"role": "user", "content": instruction}],
            temperature=0,
            response_format=LogRecord,
        )
        print(f"\nLog : {log_line}")
        print(f"Result: {resp.choices[0].message.parsed}")


def exercise_4_gst_invoice(client: AzureOpenAI,
                            local_image_path: str = "assets/GST_Invoice.png") -> None:
    """
    Exercise 4: GST Invoice → Structured Output (Single-Pass)
    Send the invoice image directly to the vision model and structure it into
    a validated schema with:
                         - invoice number, invoice date, due date
                         - seller details (company, address, GSTIN)
                         - buyer details (name, address, GSTIN, contact)
                         - line items (name, mfg date, quantity, rate, tax, amount)
                         - subtotal, grand total, amount in words
    """
    section("Exercise 4: GST Invoice → Structured Output (Single-Pass)")
    from pydantic import BaseModel
    print(f"File: {local_image_path}\n")

    class InvoiceItem(BaseModel):
        name: str
        manufacturing_date: Optional[str] = None
        quantity: float
        rate: float
        tax: Optional[float] = None
        amount: float

    class GSTInvoice(BaseModel):
        invoice_number: str
        invoice_date: str
        due_date: Optional[str] = None
        seller_company: str
        seller_address: str
        seller_gstin: str
        buyer_name: str
        buyer_address: str
        buyer_gstin: Optional[str] = None
        buyer_contact: Optional[str] = None
        line_items: List[InvoiceItem]
        subtotal: float
        grand_total: float
        amount_in_words: Optional[str] = None

    try:
        with open(local_image_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")
        data_url = f"data:image/png;base64,{b64}"

        # ── Single pass (Vision + Structured): image → GSTInvoice ─────────────
        # TODO: Write one client.beta.chat.completions.parse() request using MODEL,
        #       data_url, and response_format=GSTInvoice. Include a user message
        #       with text asking the model to extract all visible invoice fields,
        #       plus the invoice image as an image_url content item. Print the
        #       parsed structured result.

    except FileNotFoundError:
        print(f"⚠️  File not found: {local_image_path!r}. Make sure the invoice image is in the assets/ folder.")


def exercise_5_design_your_own(client: AzureOpenAI) -> None:
    """
    Exercise 5: Design Your Own Structured Scenario
    Think of a business case where structured JSON would be more useful than free text.
    - Define your own Pydantic schema.
    - Write a prompt for your input.
    - Run it and share the result.
    """
    section("Exercise 5: Design Your Own Structured Scenario")
    from pydantic import BaseModel

    # TODO: Define your own Pydantic schema here
    # class MySchema(BaseModel):
    #     field_1: str
    #     field_2: int
    #     ...

    your_input = ""  # TODO: Replace with your own input text

    # TODO: Write the full OpenAI request here using client.beta.chat.completions.parse()
    #       with your schema as response_format. Print the structured result.



# ─── MAIN ────────────────────────────────────────────────────────────────────

def main() -> None:
    api_key = get_api_key()
    client = build_client(api_key)

    exercise_1_sarcasm(client)
    exercise_2_missing_price(client)
    exercise_3_mixed_log_severities(client)
    exercise_4_gst_invoice(client)
    exercise_5_design_your_own(client)


if __name__ == "__main__":
    main()
