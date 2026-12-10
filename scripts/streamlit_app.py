"""Sales Assistant - Streamlit chat UI for the FMCG sales team.

Run:  streamlit run scripts/streamlit_app.py
The offline planner answers from the validated data with no API. With a free provider key (Gemini by default) the LLM
becomes the chatbot: it picks the data tools (llm_tools.py), and every figure must come from a tool result.
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from llm_tools import llm_agent
from sales_agent import SalesAgent

PROCESSED = Path(__file__).resolve().parent.parent / "data" / "processed"
MODEL_KEYS = ["sales", "incentive", "manager_targets", "forecast", "manager_forecast", "salespeople", "customers", "products"]

MODELS = ["gemini-3.5-flash", "gemini-3.5-flash-lite"]  # second one is the fallback if the first is rate-limited or unavailable

EXAMPLES = [
    "What were Karan Kumar's sales in FY 2025-26?",
    "Simran Singh target attainment",
    "How much incentive did Rahul Reddy earn in March 2026?",
    "What does Sneha Shah need to reach the next slab this month?",
    "Is Rohit Mehta eligible for manager share?",
    "Top 5 customers",
    "Worst performing salespeople by attainment",
    "Forecast for Pooja Nair",
    "Which regions saw a decline?",
    "How is the incentive calculated?",
]

st.set_page_config(page_title="Sales Assistant", page_icon="💬", layout="wide")


@st.cache_resource(show_spinner="Loading sales data...")
def load_agent() -> SalesAgent:
    model = {k: pd.read_parquet(PROCESSED / f"{k}.parquet") for k in MODEL_KEYS}
    return SalesAgent(model)


def secret(name: str) -> str:
    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return os.getenv(name, "")


def llm_config() -> dict | None:
    key = secret("GEMINI_API_KEY")
    if not key:
        return None
    return {"api_key": key, "base_url": "https://generativelanguage.googleapis.com/v1beta/openai", "model": secret("GEMINI_MODEL") or MODELS[0]}


def sidebar():
    st.sidebar.subheader("Try asking")
    for i, ex in enumerate(EXAMPLES):
        if st.sidebar.button(ex, key=f"ex{i}", width="stretch"):
            st.session_state.pending = ex
    if st.sidebar.button("Clear chat", width="stretch"):
        st.session_state.messages = []
        st.rerun()


def render(msg: dict, idx: int):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] != "assistant":
            return
        if msg.get("note"):
            st.caption(msg["note"])
        ch = msg.get("chart")
        if ch:
            fig = go.Figure(go.Scatter(x=ch["x"], y=ch["y"], mode="lines+markers") if ch["kind"] == "line" else go.Bar(x=ch["x"], y=ch["y"]))
            fig.update_layout(title=ch["title"], height=320, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig, width="stretch", key=f"chart{idx}")
        if msg.get("table") is not None:
            st.dataframe(msg["table"], width="stretch")
        for j, f in enumerate(msg.get("followups", [])):
            if st.button(f, key=f"fu{idx}_{j}"):
                st.session_state.pending = f


def answer(agent: SalesAgent, q: str, cfg, history, chat):
    persona, notes = None, []
    if cfg:
        models = [cfg["model"]] + [m for m in MODELS if m != cfg["model"]]
        for m in models:
            try:
                r = llm_agent(q, chat, agent, {**cfg, "model": m}, persona)
            except Exception as e:
                err = str(e)
                if m == models[-1] or not any(c in err for c in ("429", "404", "500", "503", "timed out")):
                    notes.append(f"AI service unavailable ({err[:90]}), answered directly from the data.")
                    break
                continue
            trace = [{"tool": t.tool, "args": t.args, "summary": t.summary} for t in r["trace"]]
            if not r["ungrounded"]:
                return {"role": "assistant", "content": r["answer"], "chart": r["chart"], "trace": trace, "followups": []}
            fallback = agent.ask(q, persona)
            if fallback.unknown:
                return {"role": "assistant", "content": r["answer"], "chart": r["chart"], "trace": trace,
                        "note": f"⚠️ Could not fully verify this reply: it mentions figures the data tools did not return ({', '.join(f'{n:g}' for n in r['unseen'][:5])})."}
            notes.append("The AI reply contained figures not returned by the data tools, so the grounded answer is shown.")
            break
    reply = agent.ask(q, persona)
    return {"role": "assistant", "content": reply.answer, "note": " · ".join(notes), "chart": reply.chart, "table": reply.table,
            "trace": [{"tool": t.tool, "args": t.args, "summary": t.summary} for t in reply.trace], "followups": reply.followups}


def main():
    agent = load_agent()
    cfg = llm_config()
    sidebar()
    st.session_state.setdefault("messages", [])
    st.title("Sales Assistant")
    st.caption("Ask about sales, targets and achievement, incentives, manager eligibility and forecasts · data: FY 2023-24 to FY 2025-26")
    if not cfg:
        st.warning("AI key not configured (GEMINI_API_KEY) - answering offline from the data only.")

    msgs = st.session_state.messages
    if not msgs:
        msgs.append({"role": "assistant", "content": agent._help().answer})
    for i, m in enumerate(msgs):
        render(m, i)

    q = st.chat_input("Ask a sales question...") or st.session_state.pop("pending", None)
    if q:
        history = [(msgs[i]["content"], msgs[i + 1]["content"]) for i in range(len(msgs) - 1) if msgs[i]["role"] == "user" and msgs[i + 1]["role"] == "assistant"]
        chat = [{"role": m["role"], "content": m["content"]} for m in msgs[1:]]
        msgs.append({"role": "user", "content": q})
        with st.spinner("Thinking..."):
            msgs.append(answer(agent, q, cfg, history, chat))
        st.rerun()


main()

