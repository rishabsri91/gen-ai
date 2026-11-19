"""
Element LLM Gateway — Connection Examples
==========================================
Demonstrates three ways to call LLMs through Walmart's Element gateway:
  1. Raw REST API (requests)
  2. OpenAI SDK (AzureOpenAI + httpx)
  3. Anthropic SDK
  4. Google Gemini SDK

Run:
#install packages
        pip3 install -r requirements.txt
#run the python script
        python3 element_connect.py
"""

import os
import json
import ssl
import getpass
import requests
import httpx

# ─── SETUP ────────────────────────────────────────────────────────────────────

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
WMT_CA_PATH = os.path.join(SCRIPT_DIR, "ca-bundle.crt")

GATEWAY_URL = "https://<your-llm-gateway-endpoint>"

# SSL env vars for libraries that read them (requests, google-genai, anthropic)
os.environ["SSL_CERT_FILE"] = WMT_CA_PATH
os.environ["REQUESTS_CA_BUNDLE"] = WMT_CA_PATH


def get_api_key() -> str:
    return getpass.getpass("Paste your Element API key from PassPass: ")


# ─── 1. REST API ──────────────────────────────────────────────────────────────

def demo_rest_api(api_key: str):
    print("\n" + "=" * 60)
    print("1. REST API (requests)")
    print("=" * 60)

    headers = {
        "X-Api-Key": api_key,
        "Content-Type": "application/json",
    }
    url = f"{GATEWAY_URL}/v1/openai"
    payload = {
        "model": "gpt-5-mini",
        "model-version": "2025-08-07",
        "api-version": "2025-04-01-preview",
        "task": "chat/completions",
        "model-params": {
            "messages": [
                {"role": "user", "content": "What is the capital of France?"}
            ],
        },
    }

    response = requests.post(url, headers=headers, json=payload, verify=WMT_CA_PATH)
    data = response.json()
    print(data)
    message_content = data["choices"][0]["message"]["content"]
    print(f"Response: {message_content}")


# ─── 2. OPENAI SDK ────────────────────────────────────────────────────────────

def demo_openai_sdk(api_key: str):
    print("\n" + "=" * 60)
    print("2. OpenAI SDK (AzureOpenAI + httpx)")
    print("=" * 60)

    from openai import AzureOpenAI

    ssl_context = ssl.create_default_context()
    ssl_context.load_verify_locations(WMT_CA_PATH)

    http_client = httpx.Client(
        verify=ssl_context,
        headers={
            "X-Api-Key": api_key,
            "Content-Type": "application/json",
        },
    )

    client = AzureOpenAI(
        api_key="<ignored>",
        http_client=http_client,
        azure_endpoint=GATEWAY_URL,
        azure_deployment="gpt-4o-mini@2024-07-18",
        api_version="2025-04-01-preview",
    )

    response = client.chat.completions.create(
        model="gpt-5-mini",
        messages=[
            {"role": "user", "content": "What is the capital of france?"}
        ],
    )
    print(f"Response: {response.choices[0].message.content}")

    print("Without prior context")
    response = client.chat.completions.create(
        model="gpt-5-mini",
        messages=[
            {"role": "user", "content": "Can you also tell me what is the currency"}
        ],
    )
    print(f"Response: {response.choices[0].message.content}")


    print("With prior context")
    response = client.chat.completions.create(
        model="gpt-5-mini",
        messages=[
            {"role": "user", "content": "What is the capital of france?"},
            {"role": "assistant", "content": "The capital of France is Paris."},
            {"role": "user", "content": "Can you also tell me what is the currency"}
        ],
    )
    print(f"Response: {response.choices[0].message.content}")

    print("Using a system prompt")
    response = client.chat.completions.create(
            model="gpt-5-mini",
            messages=[
                {"role": "system", "content": "Only talk about things related to countries and geography"},
                {"role": "user", "content": "What is the capital of france?"},
                {"role": "assistant", "content": "The capital of France is Paris."},
                {"role": "user", "content": "You are a physicist. Can you tell me what is gravity"}
            ],
        )
    print(f"Response: {response.choices[0].message.content}")
    


# ─── 3. ANTHROPIC SDK ─────────────────────────────────────────────────────────

def demo_anthropic_sdk(api_key: str):
    print("\n" + "=" * 60)
    print("3. Anthropic SDK")
    print("=" * 60)

    import anthropic

    ssl_context = ssl.create_default_context()
    ssl_context.load_verify_locations(WMT_CA_PATH)

    client = anthropic.Anthropic(
        api_key=api_key,
        base_url=GATEWAY_URL,
        http_client=anthropic.DefaultHttpxClient(verify=ssl_context),
        default_headers={"anthropic-version": "vertex-2023-10-16"},
    )

    message = client.messages.create(
        model="claude-sonnet-5",
        max_tokens=1024,
        messages=[
            {
                "role": "user",
                "content": "How do I add two numbers in Python in a single line? Provide only two samples.",
            }
        ],
    )
    print(f"Response: {message.content[0].text}")


# ─── 4. GEMINI SDK ────────────────────────────────────────────────────────────

def demo_gemini_sdk(api_key: str):
    print("\n" + "=" * 60)
    print("4. Google Gemini SDK")
    print("=" * 60)

    from google.genai import Client

    client = Client(
        api_key=api_key,
        vertexai=False,
        http_options={"base_url": GATEWAY_URL},
    )

    response = client.models.generate_content(
        model="gemini-2.5-flash@001",
        contents="Who discovered the theory of Gravity?",
    )
    print(f"Response: {response.text}")


# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    api_key = get_api_key()

    #demo_rest_api(api_key)
    demo_openai_sdk(api_key)
    #demo_anthropic_sdk(api_key)
    #demo_gemini_sdk(api_key)

    print("\n" + "=" * 60)
    print("All demos complete.")
    print("=" * 60)


if __name__ == "__main__":
    main()
