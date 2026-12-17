"""
LangGraph Essentials — Build A Workflow
========================================
Email triage agent that classifies incoming emails, optionally routes them
through a human review step, and sends replies.

Run:
    python3 email_agent.py

The LangGraph workflow diagram is saved as email_workflow_graph.png and
opened automatically in your default image viewer.
"""

import os
import sys
import uuid
import getpass
import subprocess
import platform
import ssl
import httpx
from typing import Literal, TypedDict

from openai import AzureOpenAI
from langchain_openai import AzureChatOpenAI
from langgraph.types import Command, interrupt
from langgraph.graph import END, START, StateGraph
from langgraph.checkpoint.memory import InMemorySaver

# ─── CONFIG ───────────────────────────────────────────────────────────────────

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
WMT_CA_PATH = os.path.join(SCRIPT_DIR, "..", "..", "ca-bundle.crt")
GATEWAY_URL = "https://<your-llm-gateway-endpoint>"

api_key = getpass.getpass("Paste your Element API key from PassPass: ")

context = ssl.create_default_context()
context.load_verify_locations(WMT_CA_PATH)

http_client = httpx.Client(
    verify=context,
    headers={"X-Api-Key": api_key, "Content-Type": "application/json"},
)

llm = AzureChatOpenAI(
    api_key="<ignored>",
    http_client=http_client,
    azure_endpoint=GATEWAY_URL,
    azure_deployment="gpt-4o-mini@2024-07-18",
    api_version="2024-10-21",
)

# ─── STATE SCHEMAS ────────────────────────────────────────────────────────────

class EmailClassification(TypedDict):
    intent: Literal["question", "bug", "billing", "feature", "complex"]
    urgency: Literal["low", "medium", "high", "critical"]
    topic: str
    summary: str

class EmailAgentState(TypedDict):
    # Raw email data
    email_content: str
    sender_email: str
    email_id: str

    # Classification result
    classification: EmailClassification | None

    # Bug tracking
    ticket_id: str | None

    # Raw search results
    search_results: list[str] | None
    customer_history: dict | None

    # Generated content
    draft_response: str | None

# ─── NODES ────────────────────────────────────────────────────────────────────

def read_email(state: EmailAgentState) -> EmailAgentState:
    """Extract and parse email content."""
    pass


def classify_intent(state: EmailAgentState) -> EmailAgentState:
    """Use LLM to classify email intent and urgency."""

    structured_llm = llm.with_structured_output(EmailClassification)

    classification_prompt = f"""
    Analyze this customer email and classify it:

    Email: {state['email_content']}
    From: {state['sender_email']}

    Provide classification, including intent, urgency, topic, and summary.
    """

    classification = structured_llm.invoke(classification_prompt)
    return {"classification": classification}


def search_documentation(state: EmailAgentState) -> EmailAgentState:
    """Search knowledge base for relevant information."""

    classification = state.get("classification", {})
    query = f"{classification.get('intent', '')} {classification.get('topic', '')}"

    try:
        search_results = [
            "--Search_result_1--",
            "--Search_result_2--",
            "--Search_result_3--",
        ]
    except Exception as e:
        search_results = [f"Search temporarily unavailable: {str(e)}"]

    return {"search_results": search_results}


def bug_tracking(state: EmailAgentState) -> EmailAgentState:
    """Create or update a bug tracking ticket."""
    ticket_id = f"BUG_{uuid.uuid4()}"
    return {"ticket_id": ticket_id}


def write_response(state: EmailAgentState) -> "Command[Literal['human_review', 'send_reply']]":
    """Generate a draft response and route based on urgency."""

    classification = state.get("classification", {})

    context_sections = []

    if state.get("search_results"):
        formatted_docs = "\n".join([f"- {doc}" for doc in state["search_results"]])
        context_sections.append(f"Relevant documentation:\n{formatted_docs}")

    if state.get("customer_history"):
        context_sections.append(
            f"Customer tier: {state['customer_history'].get('tier', 'standard')}"
        )

    draft_prompt = f"""
    Draft a response to this customer email:
    {state['email_content']}

    Email intent: {classification.get('intent', 'unknown')}
    Urgency level: {classification.get('urgency', 'medium')}

    {chr(10).join(context_sections)}

    Guidelines:
    - Be professional and helpful
    - Address their specific concern
    - Use the provided documentation when relevant
    - Be brief
    """

    response = llm.invoke(draft_prompt)

    needs_review = (
        classification.get("urgency") in ["high", "critical"]
        or classification.get("intent") == "complex"
    )

    if needs_review:
        goto = "human_review"
        print("Needs approval")
    else:
        goto = "send_reply"

    return Command(update={"draft_response": response.content}, goto=goto)


def human_review(state: EmailAgentState) -> "Command[Literal['send_reply', END]]":
    """Pause for human review using interrupt."""

    classification = state.get("classification", {})

    human_decision = interrupt({
        "email_id": state["email_id"],
        "original_email": state["email_content"],
        "draft_response": state.get("draft_response", ""),
        "urgency": classification.get("urgency"),
        "intent": classification.get("intent"),
        "action": "Please review and approve/edit this response",
    })

    if human_decision.get("approved"):
        return Command(
            update={"draft_response": human_decision.get("edited_response", state["draft_response"])},
            goto="send_reply",
        )
    else:
        return Command(update={}, goto=END)


def send_reply(state: EmailAgentState) -> EmailAgentState:
    """Send the email response."""
    print(f"\nOriginal:\n{state['email_content']}")
    print(f"\nReply:\n{state['draft_response']}")
    print("✅ Sent\n")
    return {}

# ─── BUILD THE GRAPH ──────────────────────────────────────────────────────────

builder = StateGraph(EmailAgentState)

builder.add_node("read_email", read_email)
builder.add_node("classify_intent", classify_intent)
builder.add_node("search_documentation", search_documentation)
builder.add_node("bug_tracking", bug_tracking)
builder.add_node("write_response", write_response)
builder.add_node("human_review", human_review)
builder.add_node("send_reply", send_reply)

builder.add_edge(START, "read_email")
builder.add_edge("read_email", "classify_intent")
builder.add_edge("classify_intent", "search_documentation")
builder.add_edge("classify_intent", "bug_tracking")
builder.add_edge("search_documentation", "write_response")
builder.add_edge("bug_tracking", "write_response")
builder.add_edge("send_reply", END)

memory = InMemorySaver()
app = builder.compile(checkpointer=memory)

# ─── VISUALISE ────────────────────────────────────────────────────────────────

def open_image(path: str) -> None:
    """Open an image file with the default OS viewer."""
    system = platform.system()
    try:
        if system == "Darwin":
            subprocess.Popen(["open", path])
        elif system == "Windows":
            os.startfile(path)
        else:
            subprocess.Popen(["xdg-open", path])
    except Exception as e:
        print(f"Could not open image automatically: {e}")
        print(f"Open it manually: {path}")


# Save and display the architecture diagram
arch_path = os.path.join(SCRIPT_DIR, "assets", "EmailWorkflow.png")
if os.path.exists(arch_path):
    print(f"\n📊 Architecture diagram: {arch_path}")
    open_image(arch_path)

# Save and display the LangGraph workflow diagram
graph_png_path = os.path.join(SCRIPT_DIR, "email_workflow_graph.png")
try:
    graph_bytes = app.get_graph().draw_mermaid_png()
    with open(graph_png_path, "wb") as f:
        f.write(graph_bytes)
    print(f"📊 LangGraph diagram saved: {graph_png_path}")
    open_image(graph_png_path)
except Exception as e:
    print(f"Could not generate graph diagram: {e}")

# ─── TEST 1: Single email ─────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("TEST 1 — Single urgent billing email")
print("=" * 60)

initial_state = {
    "email_content": "I was charged twice for my subscription! This is urgent!",
    "sender_email": "customer@example.com",
    "email_id": "email_123",
}

config = {"configurable": {"thread_id": "customer_123"}}
result = app.invoke(initial_state, config)

print(f"\n{'─' * 60}")
print("ORIGINAL COMPLAINT:")
print(f"{'─' * 60}")
print(initial_state["email_content"])
print(f"\n{'─' * 60}")
print("DRAFT RESPONSE:")
print(f"{'─' * 60}")
print(result["draft_response"])
print(f"{'─' * 60}\n")

action = input("Action — [a]pprove / [e]dit / [r]eject: ").strip().lower()

if action == "a":
    human_response = Command(resume={"approved": True, "edited_draft": None})
    app.invoke(human_response, config)
    print("✅ Email approved and sent!")
elif action == "e":
    edited = input("Paste your edited version:\n> ")
    human_response = Command(resume={"approved": True, "edited_response": edited})
    app.invoke(human_response, config)
    print("✅ Edited email sent!")
else:
    human_response = Command(resume={"approved": False})
    app.invoke(human_response, config)
    print("❌ Email rejected — will be handled manually.")

# ─── TEST 2: Batch of emails ──────────────────────────────────────────────────

print("\n" + "=" * 60)
print("TEST 2 — Batch of 5 emails")
print("=" * 60 + "\n")

email_content = [
    "I was charged two times for my subscription! This is urgent!",
    "I was wondering if this was available in blue?",
    "Can you tell me how long the sale is on?",
    "The tire won't stay on the car!",
    "My subscription is going to end in a few months, what is the new rate?",
]

needs_approval = []

for i, content in enumerate(email_content):
    initial_state = {
        "email_content": content,
        "sender_email": "customer@example.com",
        "email_id": f"email_{i}",
    }
    print(f"{initial_state['email_id']}: ", end="")

    thread_id = uuid.uuid4()
    config = {"configurable": {"thread_id": thread_id}}
    result = app.invoke(initial_state, config)

    if "__interrupt__" in result.keys():
        result["thread_id"] = thread_id
        needs_approval.append(result)

# Human review loop
print(f"\n{'─' * 60}")
print(f"{len(needs_approval)} email(s) need your review")
print(f"{'─' * 60}\n")

for item in needs_approval:
    thread_id = item["thread_id"]
    config = {"configurable": {"thread_id": thread_id}}
    interrupt_data = item["__interrupt__"][0].value

    print(f"Email ID : {interrupt_data['email_id']}")
    print(f"Urgency  : {interrupt_data['urgency']}")
    print(f"Intent   : {interrupt_data['intent']}")
    print(f"\nOriginal:\n{interrupt_data['original_email']}\n")
    print(f"Draft:\n{interrupt_data['draft_response']}\n")
    print("─" * 60)
    sys.stdout.flush()

    action = input("Action — [a]pprove / [e]dit / [r]eject: ").strip().lower()

    if action == "a":
        human_response = Command(resume={"approved": True})
        app.invoke(human_response, config)
        print(f"✅ {interrupt_data['email_id']} approved and sent.\n")
    elif action == "e":
        edited = input("Paste your edited version:\n> ")
        human_response = Command(resume={"approved": True, "edited_response": edited})
        app.invoke(human_response, config)
        print(f"✅ {interrupt_data['email_id']} edited and sent.\n")
    else:
        human_response = Command(resume={"approved": False})
        app.invoke(human_response, config)
        print(f"❌ {interrupt_data['email_id']} rejected — will be handled manually.\n")

    print("─" * 60 + "\n")
