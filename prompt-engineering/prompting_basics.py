"""
Basic Prompting Techniques
==========================
Demonstrates core prompting patterns through the Element LLM Gateway:

  1. Role Prompting
  2. Zero-Shot Prompting
  3. Few-Shot Prompting
  4. Chain-of-Thought
  5. Few-Shot Chain-of-Thought
  6. Zero-Shot Chain-of-Thought
  7. Prompt Chaining (multi-step)
  8. System Prompts (same prompt, different tone)
  9. Playground

Run:
    python3 prompting_basics.py
"""

import ssl
import os
import getpass
import httpx
from openai import AzureOpenAI

# ─── SETUP ────────────────────────────────────────────────────────────────────


ELEMENT_KEY = getpass.getpass("Paste your Element API key from PassPass: ")


context = ssl.create_default_context()
context.load_verify_locations("ca-bundle.crt")

http_client = httpx.Client(
    verify=context,
    headers={
        "X-Api-Key": ELEMENT_KEY,
        "Content-Type": "application/json",
    },
)

client = AzureOpenAI(
    api_key="<ignored>",
    http_client=http_client,
    azure_endpoint="https://<your-llm-gateway-endpoint>",
    azure_deployment="gpt-4o-mini@2024-07-18",
    api_version="2025-04-01-preview",
)


def get_completion(
    prompt: str,
    model: str = "gpt-4o-mini",
    temperature: float = 0.3,
    system: str = "You are a helpful assistant.",
) -> str:
    """Send a prompt and return plain text response."""
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
    )
    return response.choices[0].message.content


# ─── 1. ROLE PROMPTING ────────────────────────────────────────────────────────

def demo_role_prompting():
    print("\n" + "=" * 60)
    print("1. Role Prompting")
    print("=" * 60)
    print("Tell the model WHO it is to set tone and style.\n")

    product = (
        "KoalaKicks festive sneakers are designed for comfortable everyday wear during the "
        "holiday season. They have a flexible, cushioned fit and a washable outer material "
        "that makes routine cleanup easier after active days. The collection is available "
        "in sizes for both kids and adults, so families can find coordinated options. "
        "Each pair features seasonal colors inspired by holiday celebrations, with a limited "
        "selection available while supplies last. The sneakers can be worn for school, "
        "shopping trips, family gatherings, and other casual activities."
    )
    prompt = (
        "Write two short PDP bullets for busy parents. Mention only the facts provided, "
        "use a warm tone, and avoid unsupported claims. Product: " + product
    )

    system_msg = "You are a friendly e-commerce copywriter."
    print("System: friendly e-commerce copywriter")
    print(get_completion(prompt, system=system_msg, temperature=0.5))

    print()
    system_msg = "You are pirate. Assume the role and Talk like a pirate"
    print("System: Pirate")
    print(get_completion(prompt, system=system_msg, temperature=0.3))


# ─── 2. ZERO-SHOT PROMPTING ───────────────────────────────────────────────────

def demo_zero_shot():
    print("\n" + "=" * 60)
    print("2. Zero-Shot Prompting")
    print("=" * 60)
    print("Ask for a task WITHOUT giving examples.\n")

    review = "Shoes are comfy but delivery was late."
    prompt = (
        "Classify the sentiment of this review as one word: Positive, Neutral, or Negative. "
        "Review: " + review
    )
    print(f"Review: {review}")
    print("Sentiment:", get_completion(prompt, temperature=0))


# ─── 3. FEW-SHOT PROMPTING ────────────────────────────────────────────────────

def demo_few_shot():
    print("\n" + "=" * 60)
    print("3. Few-Shot Prompting")
    print("=" * 60)
    print("Give a couple of examples to teach the pattern.\n")

    prompt = (
        "Example:"
        "Review: Love the fit and look! -> Label: Positive"
        "Review: It's okay, nothing special. -> Label: Neutral"
        "Review: Box was crushed and arrived 3 days late. -> Label:"
    )
    print("Review: Box was crushed and arrived 3 days late.")
    print("Label:", get_completion(prompt, temperature=0))


# ─── 4. CHAIN-OF-THOUGHT ──────────────────────────────────────────────────────

def demo_chain_of_thought():
    print("\n" + "=" * 60)
    print("4. Chain-of-Thought (brief reasoning)")
    print("=" * 60)
    print("Ask for short reasoning steps before the final answer.\n")

    prompt = (
        "A shopper buys two items priced at ₹499 and ₹799. There is a 10% discount on the total. "
        "Show your reasoning in 2–3 short steps, then give the final total on a new line starting with 'Answer: ₹'."
    )
    print(get_completion(prompt, temperature=0.2))


# ─── 5. FEW-SHOT CHAIN-OF-THOUGHT ────────────────────────────────────────────

def demo_few_shot_cot():
    print("\n" + "=" * 60)
    print("5. Few-Shot Chain-of-Thought")
    print("=" * 60)
    print("Give one example of reasoning, then a new question.\n")

    prompt = (
        "Example:"
        "Question: A cart has items ₹300 and ₹200. Tax is 5% on the total."
        "Reasoning: Add 300+200=500; 5% of 500 is 25; total 525."
        "Answer: ₹525"
        "Now you try:"
        "Question: A cart has items ₹1200 and ₹300. Discount is 15% on the total."
        "Show brief reasoning (2–3 steps) and final line 'Answer: ₹'."
    )
    print(get_completion(prompt, temperature=0.2))


# ─── 6. ZERO-SHOT CHAIN-OF-THOUGHT ───────────────────────────────────────────

def demo_zero_shot_cot():
    print("\n" + "=" * 60)
    print("6. Zero-Shot Chain-of-Thought")
    print("=" * 60)
    print("Ask for brief reasoning with NO examples.\n")

    prompt = (
        "A store opens at 10:00 and closes at 19:30. How many hours is it open? "
        "Think Step-By-Step. Give 1–2 short steps, then a final line 'Answer: X hours Y minutes'."
    )
    print(get_completion(prompt, temperature=0.2))


# ─── 7. PROMPT CHAINING ───────────────────────────────────────────────────────

def demo_prompt_chaining():
    print("\n" + "=" * 60)
    print("7. Prompt Chaining (multi-step)")
    print("=" * 60)
    print("Break work into small steps and reuse outputs.\n")

    text = (
        "KoalaKicks is preparing a festive sneaker collection for the upcoming holiday "
        "season, with a launch campaign aimed at families shopping for versatile casual "
        "footwear. The sneakers are built for everyday comfort and feature a flexible fit "
        "with soft cushioning for school days, errands, weekend outings, and family events. "
        "Their washable outer material is intended to make cleaning easier after regular use, "
        "while the shoes should still be cared for according to the product instructions. "
        "The collection includes sizes for young children, older children, and adults, "
        "making it possible for family members to choose from the same seasonal range. "
        "Designs use a curated palette of limited seasonal colors, including evergreen, "
        "cranberry, and snow-inspired neutrals, and availability may vary by size and color. "
        "Because the colors are part of a limited holiday release, shoppers should check "
        "current availability before selecting a pair."
    )

    # Step 1: Extract only the source facts
    prompt1 = (
        "Extract exactly 4 concise product facts from the note below. "
        "Return one fact per line as a bullet. Do not add details that are not stated.\n\n"
        "<product_note>\n"
        + text
        + "\n</product_note>"
    )
    facts = get_completion(prompt1, temperature=0.2)
    print("Step 1 — Extracted facts:")
    print(facts)

    # Step 2: Transform the verified facts into customer-facing copy
    prompt2 = (
        "Write a friendly product description in exactly 60 words using only the facts "
        "inside <facts>. Mention the available sizes and washable material. "
        "End with a simple call to action. Do not invent prices, guarantees, or features.\n\n"
        "<facts>\n"
        + facts
        + "\n</facts>"
    )
    print("\nStep 2 — Product description:")
    print(get_completion(prompt2, temperature=0.6))


# ─── 8. SYSTEM PROMPTS ────────────────────────────────────────────────────────

def demo_system_prompts():
    print("\n" + "=" * 60)
    print("8. System Prompts (same prompt, different tone)")
    print("=" * 60)
    print("Change the system message to control tone.\n")

    base_prompt = "Explain the return policy in 2 sentences."

    print("System = friendly copywriter")
    print(get_completion(base_prompt, system="You are a friendly e-commerce copywriter.", temperature=0.4))

    print("\nSystem = strict compliance officer")
    print(get_completion(
        base_prompt,
        system="You are a strict compliance officer who writes clearly and precisely.",
        temperature=0.2,
    ))


# ─── 9. PLAYGROUND ────────────────────────────────────────────────────────────

def demo_playground():
    print("\n" + "=" * 60)
    print("9. Playground — try anything")
    print("=" * 60)
    print("Modify the prompt, system, or temperature below.\n")

    system_msg = "You are a helpful assistant."
    prompt = "Write a one-sentence tip for choosing comfortable sneakers."
    print(get_completion(prompt, system=system_msg, temperature=0.6))


# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    #demo_role_prompting()
    #demo_zero_shot()
    #demo_few_shot()
    demo_chain_of_thought()
    #demo_few_shot_cot()
    #demo_zero_shot_cot()
    #demo_prompt_chaining()
    #demo_system_prompts()
    #demo_playground()

    print("\n" + "=" * 60)
    print("All demos complete.")
    print("=" * 60)


if __name__ == "__main__":
    main()
