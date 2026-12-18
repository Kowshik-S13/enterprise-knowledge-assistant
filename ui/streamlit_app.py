"""Enterprise Knowledge Assistant demo UI — a thin client over the HTTP API.

    streamlit run ui/streamlit_app.py

Shows streaming answers, the model's reasoning summary, every tool call, and approval cards
for tool calls that need a human decision. Photos can be attached to a question.
"""

from __future__ import annotations

import base64
import json
import os
from collections.abc import Iterator
from typing import Any

import httpx
import streamlit as st

API_URL = os.getenv("ATLAS_API_URL", "http://127.0.0.1:8000")
API_KEY = os.getenv("ATLAS_UI_API_KEY", "")

st.set_page_config(page_title="Knowledge Assistant", page_icon="🧭", layout="wide")


# ── API client ───────────────────────────────────────────────────────────────
def headers() -> dict[str, str]:
    h = {"X-User-Id": st.session_state.user_id}
    if st.session_state.api_key:
        h["X-API-Key"] = st.session_state.api_key
    return h


def api(method: str, path: str, **kwargs: Any) -> Any:
    resp = httpx.request(method, f"{API_URL}{path}", headers=headers(), timeout=300, **kwargs)
    if resp.status_code >= 400:
        try:
            message = resp.json()["error"]["message"]
        except Exception:
            message = resp.text
        raise RuntimeError(f"{resp.status_code}: {message}")
    return resp.json() if resp.content else None


def sse(path: str, body: dict[str, Any]) -> Iterator[tuple[str, dict[str, Any]]]:
    with httpx.stream(
        "POST", f"{API_URL}{path}", json={**body, "stream": True}, headers=headers(), timeout=300
    ) as resp:
        if resp.status_code >= 400:
            resp.read()
            raise RuntimeError(f"{resp.status_code}: {resp.text}")
        event = None
        for line in resp.iter_lines():
            if line.startswith("event:"):
                event = line.split(":", 1)[1].strip()
            elif line.startswith("data:") and event:
                yield event, json.loads(line.split(":", 1)[1].strip())
                event = None


# ── rendering ────────────────────────────────────────────────────────────────
def render_stream(events: Iterator[tuple[str, dict[str, Any]]]) -> None:
    with st.chat_message("assistant", avatar="🧭"):
        status = st.status("Thinking…", expanded=False)
        answer = st.empty()
        text, reasoning = "", ""
        for event, data in events:
            if event == "reasoning":
                reasoning += data["text"]
            elif event == "token":
                text += data["text"]
                answer.markdown(text + "▌")
            elif event == "handoff":
                status.update(label=f"Supervisor → {data['to']}")
                status.write(f"🧭 Supervisor → **{data['to']}**: {data['task'].split('] ', 1)[-1]}")
            elif event == "tool_call":
                status.update(label=f"Using {data['name']}…")
                status.write(f"→ `{data['name']}` {json.dumps(data['args'])}")
            elif event == "tool_result":
                icon = "✅" if data["status"] == "success" else "⚠️"
                status.write(f"{icon} `{data['name']}`: {data['preview'][:200]}")
            elif event == "approval_required":
                status.update(label="Waiting for your approval", state="error")
            elif event == "error":
                st.error(data["message"])
        answer.markdown(text)
        if reasoning:
            status.write(f"**Reasoning summary:** {reasoning[:1500]}")
        if text:
            status.update(label="Done", state="complete")


def render_history(thread: dict[str, Any]) -> None:
    results = {m["tool_call_id"]: m for m in thread["messages"] if m["role"] == "tool"}
    for m in thread["messages"]:
        if m["role"] == "user":
            with st.chat_message("user"):
                st.markdown(m["content"])
                for url in m.get("images", []):
                    st.image(base64.b64decode(url.partition(",")[2]), width=320)
        elif m["role"] == "handoff":
            st.caption(f"🧭 {m['content']}")
        elif m["role"] == "assistant":
            if not (m["content"] or m["tool_calls"]):
                continue
            with st.chat_message("assistant", avatar="🧭"):
                if m.get("reasoning"):
                    with st.expander("Reasoning summary"):
                        st.caption(m["reasoning"])
                for tc in m["tool_calls"]:
                    res = results.get(tc["id"])
                    icon = "⏳" if res is None else ("✅" if res["status"] == "success" else "⚠️")
                    with st.expander(f"{icon} {tc['name']}({json.dumps(tc['args'])[:80]})"):
                        st.json(tc["args"])
                        if res:
                            st.code(res["content"][:2000], language=None)
                if m["content"]:
                    st.markdown(m["content"])


def render_approvals(thread_id: str, pending: list[dict[str, Any]]) -> None:
    st.warning("The agent wants to run the tool calls below. Review each one.", icon="🛡️")
    with st.form("approvals"):
        decisions = []
        for req in pending:
            st.markdown(f"**{req['tool']}** — _{req['risk']}_")
            action = st.radio(
                "Decision",
                ["approve", "edit", "reject"],
                horizontal=True,
                key=f"a-{req['tool_call_id']}",
            )
            args = st.text_area(
                "Arguments (editable)",
                json.dumps(req["args"], indent=2),
                key=f"x-{req['tool_call_id']}",
            )
            reason = st.text_input("Reason (for rejections)", key=f"r-{req['tool_call_id']}")
            decision: dict[str, Any] = {"tool_call_id": req["tool_call_id"], "action": action}
            if action == "edit":
                try:
                    decision["args"] = json.loads(args)
                except json.JSONDecodeError:
                    st.error(f"Arguments for {req['tool']} are not valid JSON.")
                    st.stop()
            if action == "reject" and reason:
                decision["reason"] = reason
            decisions.append(decision)
            st.divider()
        if st.form_submit_button("Submit decisions", type="primary"):
            render_stream(sse(f"/v1/threads/{thread_id}/approvals", {"decisions": decisions}))
            st.rerun()


# ── page ─────────────────────────────────────────────────────────────────────
st.session_state.setdefault("user_id", "demo-user")
st.session_state.setdefault("api_key", API_KEY)
st.session_state.setdefault("thread_id", None)

with st.sidebar:
    st.title("🧭 Knowledge Assistant")
    st.caption("LangGraph agent · tools · memory · human approval")
    st.session_state.user_id = st.text_input("User id", st.session_state.user_id)
    st.session_state.api_key = st.text_input("API key", st.session_state.api_key, type="password")

    try:
        threads = api("GET", "/v1/threads")
    except Exception as exc:
        st.error(f"API not reachable at {API_URL}\n\n{exc}")
        st.stop()

    if st.button("➕ New conversation", use_container_width=True):
        st.session_state.thread_id = api("POST", "/v1/threads")["thread_id"]
        st.rerun()
    for t in threads:
        label = ("▶ " if t["thread_id"] == st.session_state.thread_id else "") + t["title"][:40]
        if st.button(label, key=t["thread_id"], use_container_width=True):
            st.session_state.thread_id = t["thread_id"]
            st.rerun()

    st.subheader("Long-term memory")
    for mem in api("GET", "/v1/memories"):
        col1, col2 = st.columns([5, 1])
        col1.caption(mem["content"])
        if col2.button("✕", key=f"del-{mem['id']}"):
            api("DELETE", f"/v1/memories/{mem['id']}")
            st.rerun()

if st.session_state.thread_id is None:
    st.session_state.thread_id = (
        threads[0]["thread_id"] if threads else api("POST", "/v1/threads")["thread_id"]
    )

thread_id = st.session_state.thread_id
thread = api("GET", f"/v1/threads/{thread_id}")
if not thread["messages"]:
    st.info(
        "Try: *“How much did Northwind's revenue grow from Q2 to Q3 2026, and how does that "
        "compare with the warehouse-robotics market?”* — it uses all three tools."
    )
render_history(thread)

if thread["pending_approvals"]:
    render_approvals(thread_id, thread["pending_approvals"])
elif submitted := st.chat_input(
    "Ask the assistant… (you can attach up to 3 photos)",
    accept_file="multiple",
    file_type=["png", "jpg", "jpeg", "webp", "gif"],
):
    files = list(submitted.files or [])[:3]
    prompt = (submitted.text or "").strip() or "What does this image show?"
    with st.chat_message("user"):
        st.markdown(prompt)
        for f in files:
            st.image(f.getvalue(), width=320)
    body = {
        "message": prompt,
        "images": [base64.b64encode(f.getvalue()).decode("ascii") for f in files],
    }
    try:
        render_stream(sse(f"/v1/threads/{thread_id}/messages", body))
    except (RuntimeError, httpx.HTTPError) as exc:
        st.error(str(exc))
    else:
        st.rerun()
