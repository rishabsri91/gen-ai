"""
Multimodal Prompting — Exercises
================================
Hands-on exercises for analyzing charts, extracting invoice data, and
creating custom image-plus-text workflows with a vision model.

Run:
  cd prompt-engineering
  python multimodal_prompting_exercises.py

Requirements:
  pip install openai httpx
"""

import base64
import os
import ssl
from pathlib import Path

import httpx
from dotenv import load_dotenv
from openai import AzureOpenAI

# ─── 0) SETUP ────────────────────────────────────────────────────────────────

GATEWAY_URL = "https://<your-llm-gateway-endpoint>"
WMT_CA_PATH = "ca-bundle.crt"

MODEL_VISION = "gpt-4o"       # vision-capable model
MODEL_FAST   = "gpt-4o-mini"  # cheaper/faster text model (used later if needed)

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


def load_image_as_data_url(local_path: str, mime: str = "image/jpeg") -> str:
    """Read a local image file and return it as a base64 data URL."""
    with open(local_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    return f"data:{mime};base64,{b64}"


# ─── EXERCISE 1) CHART ANALYSIS (Local File) ─────────────────────────────────
# Analyse a revenue chart for two different audiences:
#   • A business audience  → 2 concise bullets (growth trend + driver composition)
#   • A 10-year-old        → 2 plain-English sentences

def exercise_1_chart_analysis(client: AzureOpenAI,
                               local_image_path: str = "assets/Committed-Monthly-Recurring-Revenue-Chart.webp") -> None:
    section("Exercise 1) Chart Analysis — Dual Audience (Local File)")
    print(f"File: {local_image_path}\n")

    try:
        data_url = load_image_as_data_url(local_image_path, mime="image/webp")

        # ── Part A: Business audience (2 bullets) ────────────────────────────
        print("--- Part A: Business audience (2 bullets) ---")
        prompt_a = ""  # TODO: Write a prompt asking for 2 bullets — one on growth trend, one on driver composition
        resp_a = client.chat.completions.create(
            model=MODEL_VISION,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt_a},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }],
            temperature=0.2,
        )
        print(resp_a.choices[0].message.content)

        # ── Part B: Explain to a 10-year-old (2 simple sentences) ────────────
        print("\n--- Part B: Explain to a 10-year-old (2 simple sentences) ---")
        # TODO: Write the full OpenAI request here.
        #       Use client.chat.completions.create() with MODEL_VISION and data_url.
        #       Your prompt should ask for the chart to be explained to a 10-year-old
        #       in 2 simple sentences. Print the response when done.


    except FileNotFoundError:
        print(f"⚠️  File not found: {local_image_path!r}. Make sure the chart image is in the assets/ folder.")


# ─── EXERCISE 2) GST INVOICE EXTRACTION (Local File) ─────────────────────────
# Extract structured fields from a GST tax invoice image.

def exercise_2_gst_invoice_extraction(client: AzureOpenAI,
                                       local_image_path: str = "assets/GST_Invoice.png") -> None:
    section("Exercise 2) GST Invoice Extraction (Local File)")
    print(f"File: {local_image_path}\n")

    try:
        data_url = load_image_as_data_url(local_image_path, mime="image/png")

        # TODO: Write the full OpenAI request here.
        #       Use client.chat.completions.create() with MODEL_VISION and data_url.
        #       Your prompt should extract: invoice number, invoice date, due date,
        #       seller details (company, address, GSTIN), buyer details (name, address,
        #       GSTIN, contact), all line items, subtotal, grand total, and amount in words.
        #       Print the response when done.


    except FileNotFoundError:
        print(f"⚠️  File not found: {local_image_path!r}. Make sure the invoice image is in the assets/ folder.")


# ─── EXERCISE 3) DESIGN YOUR OWN MULTIMODAL SCENARIO ─────────────────────────
# Think of a situation where combining image + text prompting could help.
# Fill in YOUR_IMAGE_PATH and YOUR_PROMPT below, then run this exercise.

def exercise_3_design_your_own(client: AzureOpenAI,
                                local_image_path: str = "assets/YOUR_IMAGE_HERE.jpg",
                                mime: str = "image/jpeg") -> None:
    section("Exercise 3) Design Your Own Multimodal Scenario")

    # ── TODO: Replace with your own image path and prompt ────────────────────
    YOUR_PROMPT = (
        "Describe what you see in this image and explain how AI could help "
        "automate or improve the process shown."
        # Replace the text above with your own prompt
    )
    # ─────────────────────────────────────────────────────────────────────────

    print(f"File:   {local_image_path}")
    print(f"Prompt: {YOUR_PROMPT}\n")

    try:
        data_url = load_image_as_data_url(local_image_path, mime=mime)

        resp = client.chat.completions.create(
            model=MODEL_VISION,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": YOUR_PROMPT},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }],
            temperature=0.4,
        )
        print(resp.choices[0].message.content)

    except FileNotFoundError:
        print(
            f"⚠️  File not found: {local_image_path!r}.\n"
            "    Update 'local_image_path' to point to your image, "
            "and set 'mime' to match (image/jpeg, image/png, image/webp, etc.)."
        )



# ─── MAIN ────────────────────────────────────────────────────────────────────

def main() -> None:
    api_key = get_api_key()
    client = build_client(api_key)

    exercise_1_chart_analysis(client)
    exercise_2_gst_invoice_extraction(client)
    # exercise_3_design_your_own(client)  # Fill in your image + prompt first


if __name__ == "__main__":
    main()
