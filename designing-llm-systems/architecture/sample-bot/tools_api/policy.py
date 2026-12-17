"""
Return-window and approval-threshold rules, read from policy.md.

Resolved via __file__, not the process's current working directory --
uvicorn can be started from any directory, and this must still find the repo
root's policy.md.
"""
import os
import re
from datetime import date

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POLICY_PATH = os.path.join(REPO_ROOT, "policy.md")
APPROVAL_THRESHOLD_DEFAULT = 500.00   # fallback only; real value is read from policy section 6


def return_window_days(order):
    """Base window is 21 days (policy section 2). Orders delivered Nov-Dec get 45
    days regardless of membership; Walmart+ members otherwise get 28."""
    delivered = date.fromisoformat(order["delivered"])
    if delivered.month in (11, 12):
        return 45
    if order.get("walmart_plus"):
        return 28
    return 21


def in_return_window(order):
    delivered = date.fromisoformat(order["delivered"])
    return (date.today() - delivered).days <= return_window_days(order)


def approval_threshold():
    """Reads the $ figure out of policy section 6 instead of hardcoding it, so
    editing the policy table changes the gate without touching this file."""
    text = open(POLICY_PATH).read()
    match = re.search(r"## 6\..*?\n(.*?)(?=\n## |\Z)", text, re.S)
    section = match.group(1) if match else ""
    amounts = re.findall(r"\$([\d,]+)", section)
    return float(amounts[0].replace(",", "")) if amounts else APPROVAL_THRESHOLD_DEFAULT
