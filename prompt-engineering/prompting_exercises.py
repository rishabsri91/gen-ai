# Prompt Engineering — Hands-On Exercises (Runnable)
#
# This script contains six practical exercises:
#   1. Improve the Prompt – Be Clear, Direct, Specific
#   2. Improve the Prompt – Avoid Impreciseness
#   3. Zero-Shot vs Few-Shot Prompting
#   4. Role Prompting
#   5. Chain of Thought (CoT) Prompt
#   6. Prompt Chaining
#
# How to use:
#   1) Complete the `get_completion` helper below
#   2) Fill in the relevant prompt strings for each exercise

# =============================================================================
# 0) Setup — complete the get_completion() function
# =============================================================================

# === LLM helper: edit this to use your preferred SDK ===


def get_completion(prompt: str, **gen_kwargs) -> str:
    # Fill this up
    pass


# =============================================================================
# 1) Improve the prompt — Be clear, direct, and specific
#
# Given (vague):  "Tell me something about Paris."
# Task: Rewrite it into a clear, specific instruction.
#       Write TWO variants that differ in audience/constraints.
# =============================================================================

original_prompt = "Tell me something about Paris."
improved_prompt = ""

print(get_completion(original_prompt))
print("\n---\n")
print(get_completion(improved_prompt))


# =============================================================================
# 2) Improve the prompt — Avoid impreciseness
#
# Given (imprecise):  "Write a short story for kids."
# Task: Rewrite it with precise details (age, theme, tone, length,
#       constraints). Provide TWO alternatives.
# =============================================================================

original_prompt = "Write a short story for kids."
precise_prompt = ""

print(get_completion(original_prompt))
print("\n---\n")
print(get_completion(precise_prompt))


# =============================================================================
# 3) Zero-shot vs Few-shot prompting (Sentiment)
#
# Classify the sentiment of this review:
#   "The phone battery dies in 2 hours."
#
# - Zero-shot: ask directly.
# - Few-shot:  provide labeled examples, then classify.
# =============================================================================

review = "The phone battery dies in 2 hours."

# Zero-shot
zero_shot_prompt = ""

print(get_completion(zero_shot_prompt))

print("\n===\n")

# Few-shot
few_shot_prompt = ""

print(get_completion(few_shot_prompt))


# =============================================================================
# 4) Role prompting
#
# Write two prompts:
#   - One professional role (e.g., analyst, teacher, support agent)
#   - One creative role   (e.g., chef, poet, travel guide)
# =============================================================================

role_prompt_professional = ""
role_prompt_creative = ""

print(get_completion(role_prompt_professional))
print("\n---\n")
print(get_completion(role_prompt_creative))


# =============================================================================
# 5) Chain of Thought (CoT) — Real-world business problem
#
# Problem:
#   "Walmart had $1.2M sales in January. Sales increased 20% in February,
#    then decreased 10% in March. What were March sales?"
#
# Task: Ask the model to think step by step and show calculations before
#       giving the final number.
# =============================================================================

problem = (
    "Walmart had $1.2M sales in January. "
    "Sales increased 20% in February, then decreased 10% in March. "
    "What were March sales?"
)

# Fill in your Chain of Thought (CoT) prompt here
cot_prompt = ""

print(get_completion(cot_prompt, temperature=0))


# =============================================================================
# 6) Prompt chaining
#
# Task: Break a task into two sequential prompts.
#
# Example flow:
#   1) Summarize a product review into 3 bullets (<=10 words each)
#   2) Generate a catchy headline from the summary (<=12 words)
#
# Design your own chained prompts for a task of your choice.
# =============================================================================

# Add your code here
