"""
Multimodal Prompting
====================
Demonstrates how to prompt vision models with image URLs and local files.

Examples covered:
  1. Scene description           – image URL
  2. Receipt extraction          – local JPEG file (base64-encoded)
  3. Product label extraction    – local JPEG file (base64-encoded)
  4. Before/after shelf changes  – two local PNG files (base64-encoded)

Run:
  cd prompt-engineering
  python multimodal_prompting.py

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


# ─── 1) DESCRIBE A SCENE (Image URL) ─────────────────────────────────────────
# Working with image inputs and generating detailed visual descriptions.

def example_1_scene_description(client: AzureOpenAI) -> None:
    section("1) Scene Description (Image URL)")

    image_url = "https://upload.wikimedia.org/wikipedia/commons/1/1b/Cycling_12.jpg"
    print(f"Image: {image_url}\n")

    resp = client.chat.completions.create(
        model=MODEL_VISION,
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe the image in detail"},
                {"type": "image_url", "image_url": {"url": image_url}},
            ],
        }],
        temperature=0.2,
    )

    print(resp.choices[0].message.content)


# ─── 2) RECEIPT EXTRACTION (Local File) ──────────────────────────────────────
# Upload a local receipt and extract store, date, items, and total.

def example_2_receipt_extraction(client: AzureOpenAI,
                                  local_image_path: str = "assets/receipt_4.jpeg") -> None:
    section("2) Receipt Extraction (Local File)")
    print(f"File: {local_image_path}\n")

    try:
        # Convert image bytes → base64 → data URL (so it can be passed inline)
        data_url = load_image_as_data_url(local_image_path, mime="image/jpeg")

        # Ask the vision model to parse key details from the receipt
        resp = client.chat.completions.create(
            model=MODEL_VISION,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text",
                     "text": "Extract store name, city/state if visible, date, items ordered and total amount. Based on this, what country do you think this is from."},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }],
            temperature=0.2,
        )
        print(resp.choices[0].message.content)

    # Handle the case where the file path is invalid or the image is missing
    except FileNotFoundError:
        print(f"⚠️  File not found: {local_image_path!r}. Set local_image_path to a real image before running.")


# ─── 3) PRODUCT LABEL EXTRACTION (Local File) ────────────────────────────────
# Extract key product information from a product label image.

def example_3_product_label_extraction(client: AzureOpenAI,
                                        local_image_path: str = "assets/product_label.jpg") -> None:
    section("3) Product Label Extraction (Local File)")
    print(f"File: {local_image_path}\n")

    try:
        data_url = load_image_as_data_url(local_image_path, mime="image/jpeg")

        resp = client.chat.completions.create(
            model=MODEL_VISION,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text",
                     "text": (
                         "Extract the following from this product label: "
                         "product name, brand, ingredients, net weight, "
                         "nutritional information (if present), allergens, "
                         "and any certifications or claims (e.g. organic, non-GMO). Do you think this is a suitable drink for a child of 5 years"
                     )},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }],
            temperature=0.1,
        )
        print(resp.choices[0].message.content)

    except FileNotFoundError:
        print(f"⚠️  File not found: {local_image_path!r}. Set local_image_path to a real image before running.")


# ─── 4) BEFORE / AFTER SHELF COMPARISON (Local Files) ────────────────────────
# Compare two shelf images and highlight what changed.

def example_4_shelf_before_after(client: AzureOpenAI,
                                   before_path: str = "assets/shelf_before.png",
                                   after_path: str = "assets/shelf_after.png") -> None:
    section("4) Before / After Shelf Comparison (Local Files)")
    print(f"Before: {before_path}")
    print(f"After:  {after_path}\n")

    try:
        before_url = load_image_as_data_url(before_path, mime="image/png")
        after_url  = load_image_as_data_url(after_path,  mime="image/png")

        resp = client.chat.completions.create(
            model=MODEL_VISION,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text",
                     "text": (
                         "These are two images of the same shelf: the first is BEFORE, "
                         "the second is AFTER. Compare them and highlight the changes "
                         "in 3 concise bullets."
                     )},
                    {"type": "image_url", "image_url": {"url": before_url}},
                    {"type": "image_url", "image_url": {"url": after_url}},
                ],
            }],
            temperature=0.1,
        )
        print(resp.choices[0].message.content)

    except FileNotFoundError as e:
        print(f"⚠️  File not found: {e}. Make sure both shelf images are in the assets/ folder.")


# ─── MAIN ────────────────────────────────────────────────────────────────────

def main() -> None:
    api_key = get_api_key()
    client = build_client(api_key)

    # ── Examples (existing) ───────────────────────────────────────────────────
    #example_1_scene_description(client)  # may not work — Walmart proxy blocks external URLs
    #example_2_receipt_extraction(client)
    #example_3_product_label_extraction(client)
    example_4_shelf_before_after(client)



if __name__ == "__main__":
    main()
