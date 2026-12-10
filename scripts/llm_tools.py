"""LLM tool-calling layer for the Sales Assistant.

The LLM (any OpenAI-compatible API, e.g. Gemini) decides WHICH data tool to call and with what arguments; the tools
compute every figure from the validated data model. The final answer is rejected if it contains a number that no
tool returned.
"""
from __future__ import annotations

import json
import re

import pandas as pd

from fmcg_core import FYS, NEXT_FY, NET
from sales_agent import SalesAgent, _numbers, inr, llm_complete, pct

PERIOD_HELP = "Period text such as 'FY 2025-26', 'March 2026', 'last month', 'this month'. Empty = all three years."
GROUPS = {"region": "Region", "channel": "Sales Channel", "segment": "Product Segment", "brand": "Brand", "state": "State/Country", "product": "Product Name", "customer": "Customer Name"}


def _tool(name, desc, props, required=()):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {"type": "object", "properties": props, "required": list(required)}}}


_S = {"type": "string"}
TOOLS = [
    _tool("get_sales", "Net sales, gross billing, invoice lines and discount % for a period, optionally filtered by salesperson/manager, region, channel, segment, brand, state or customer.",
          {"period": {**_S, "description": PERIOD_HELP}, "person": {**_S, "description": "Salesperson or manager name"}, "region": _S, "channel": _S, "segment": _S, "brand": _S, "state": _S, "customer": _S}),
    _tool("sales_trend", "Net sales by financial year (FY 2023-24..FY 2025-26) and % change for each member of a dimension. Use for growth/decline questions.",
          {"group_by": {**_S, "enum": list(GROUPS)}, "person": {**_S, "description": "Optional salesperson/manager filter"}}, ["group_by"]),
    _tool("target_attainment", "Target vs actual net sales and attainment % for a salesperson (monthly targets summed over the period) or manager (individual + territory).",
          {"person": _S, "period": {**_S, "description": PERIOD_HELP}}, ["person"]),
    _tool("incentive", "Incentive earned. For a salesperson: 80% share of the pool. For a manager: the 20% share paid/forfeited. Without a person: company totals.",
          {"person": {**_S, "description": "Salesperson or manager name; omit for company totals"}, "period": {**_S, "description": PERIOD_HELP}}),
    _tool("gap_to_next_slab", "For one salesperson and one month: extra net sales needed to reach the next incentive slab, and the incentive gain.",
          {"person": _S, "month": {**_S, "description": "e.g. 'March 2026'. Empty = latest month in the data"}}, ["person"]),
    _tool("forecast", f"{NEXT_FY} net sales projection (OLS on 3 annual points). Per salesperson/manager, or company total if no person.", {"person": _S}),
    _tool("rank", "Top/bottom N ranking.",
          {"level": {**_S, "enum": ["salesperson", "manager", *GROUPS]}, "metric": {**_S, "enum": ["sales", "attainment", "incentive"], "description": "attainment/incentive only for salesperson or manager"},
           "period": {**_S, "description": PERIOD_HELP}, "n": {"type": "integer"}, "order": {**_S, "enum": ["top", "bottom"]}}, ["level", "metric"]),
    _tool("manager_eligibility", "Months in which managers met both 80% gates (individual and territory) and so earned the 20% incentive share.",
          {"manager": {**_S, "description": "Optional; omit for all managers"}, "period": {**_S, "description": PERIOD_HELP}}),
    _tool("incentive_policy", "The incentive slabs, 80/20 split and manager eligibility rules.", {}),
]


def _ent(agent: SalesAgent, name: str):
    """Resolve a full name, first name, surname or code. Raises a message the model uses to ask the user a follow-up."""
    s = (name or "").strip().lower()
    allp = [("sp", n, c) for n, c in agent.people.items()] + [("mgr", n, c) for n, c in agent.managers.items()]
    cand = [p for p in allp if s in (p[1].lower(), p[2].lower())]
    if not cand and s:
        cand = [p for p in allp if s in p[1].lower().split()]
    if not cand:
        cand = list(dict.fromkeys(agent._find_people(name or "")))
    if len(cand) == 1:
        return cand[0]
    if cand:
        opts = ", ".join(f"{n} ({'manager' if k == 'mgr' else 'salesperson'}, {c})" for k, n, c in cand)
        raise ValueError(f"'{name}' matches several people: {opts}. Do not guess - ask the user which one (full name or code).")
    raise ValueError(f"No salesperson or manager matches '{name}'. Do not guess - ask the user for the full name or salesperson/manager code.")


def run_tool(agent: SalesAgent, name: str, a: dict, ctx: dict) -> dict:
    period = agent._period(a.get("period") or a.get("month") or "")
    ent = _ent(agent, a["person"]) if a.get("person") else None

    if name == "get_sales":
        dims = agent._dim(" ".join(str(a.get(k) or "") for k in ("region", "channel", "segment", "brand", "state", "customer")))
        r = agent.tool_sales(period, ent, dims)
        out = {"scope": ent[1] if ent else "Company", "period": period["label"], "filters": [v for _, v in dims], "net_sales": inr(r["net_sales"]), "gross_billing": inr(r["gross"]), "invoice_lines": r["lines"], "discount_pct": pct(r["discount_pct"])}
        if ent and ent[0] == "sp":
            tg = agent._filter_period(agent.inc[agent.inc["Sales Person Code"] == ent[2]], period)
            out["target"] = inr(tg["Monthly Sales Target (INR)"].sum())
            out["attainment"] = pct(tg["Actual Net Sales (INR)"].sum() / tg["Monthly Sales Target (INR)"].sum())
        return out

    if name == "sales_trend":
        key = GROUPS[a["group_by"]]
        d = agent.s
        if ent:
            d = d[d["Sales Person Code"] == ent[2]] if ent[0] == "sp" else d[d["Manager Code"] == ent[2]]
        t = d.pivot_table(index=key, columns="Financial Year", values=NET, aggfunc="sum").reindex(columns=FYS).fillna(0)
        t["chg"] = t[FYS[-1]] / t[FYS[0]].where(t[FYS[0]] != 0) - 1
        t = t.sort_values("chg").head(15)
        agent._log("sales_trend", {"group_by": key, "person": ent[1] if ent else None}, f"{len(t)} members")
        ctx["chart"] = {"kind": "bar", "x": list(t.index), "y": [float(v) * 100 for v in t["chg"].fillna(0)], "title": f"{key} - net sales change {FYS[0]} to {FYS[-1]} (%)"}
        return {"group_by": key, "rows": [{"name": k, **{fy: inr(r[fy]) for fy in FYS}, f"change_{FYS[0]}_to_{FYS[-1]}": ("n/a" if pd.isna(r["chg"]) else f"{r['chg']:+.1%}")} for k, r in t.iterrows()]}

    if name == "target_attainment":
        t = agent.tool_target(period, ent)
        if ent[0] == "sp":
            return {"salesperson": ent[1], "period": period["label"], "net_sales": inr(t["actual"]), "target": inr(t["target"]), "attainment": pct(t["ach"]), "gap": inr(t["actual"] - t["target"]), "months": t["months"], "months_above_100pct": t["months_ge100"], "months_below_80pct_no_incentive": t["months_nil"]}
        return {"manager": ent[1], "period": period["label"], "individual_actual": inr(t["ind_actual"]), "individual_target": inr(t["ind_target"]), "individual_attainment": pct(t["ind_ach"]),
                "territory_actual": inr(t["terr_actual"]), "territory_target": inr(t["terr_target"]), "territory_attainment": pct(t["terr_ach"]), "months_eligible_for_manager_share": f"{t['eligible_months']} of {t['months']}"}

    if name == "incentive":
        if ent is None:
            d = agent._filter_period(agent.inc, period)
            agent._log("get_incentive", {"entity": "company", "period": period["label"]}, "aggregated")
            return {"period": period["label"], "total_pool": inr(d["Total Incentive Pool (INR)"].sum()), "salesperson_share_80pct": inr(d["Salesperson Share (80%) (INR)"].sum()), "manager_share_paid": inr(d["Manager Share (20%) (INR)"].sum()), "manager_share_unpaid": inr(d["Unpaid Manager Share (INR)"].sum())}
        r = agent.tool_incentive(period, ent)
        if ent[0] == "sp":
            out = {"salesperson": ent[1], "period": period["label"], "months": r["months"], "salesperson_incentive_80pct_share": inr(r["sp_share"]), "total_pool": inr(r["pool"]), "manager_share_paid": inr(r["mgr_paid"]), "manager_share_unpaid": inr(r["mgr_unpaid"]), "slab_mix": r["by_month"]["Incentive Tier"].value_counts().to_dict()}
            if r["months"] == 1:
                row = r["by_month"].iloc[0]
                out.update(attainment=pct(row["Target Achievement %"]), rate=f"{row['Incentive Rate %']:.2%}", net_sales=inr(row["Actual Net Sales (INR)"]))
            return out
        return {"manager": ent[1], "period": period["label"], "manager_share_earned": inr(r["mgr_paid"]), "manager_share_forfeited": inr(r["mgr_unpaid"]), "team_pool": inr(r["pool"])}

    if name == "gap_to_next_slab":
        if ent[0] != "sp":
            raise ValueError("gap_to_next_slab needs a salesperson")
        g = agent.tool_gap_to_tier(ent, period["month"] or agent.latest_month)
        out = {"salesperson": ent[1], "month": g["month"].strftime("%b-%Y"), "net_sales": inr(g["actual"]), "target": inr(g["target"]), "attainment": pct(g["ach"]), "current_rate": f"{g['rate']:.2%}", "current_pool": inr(g["pool"]),
               "manager_share_payable": g["mgr_eligible"] == "Yes"}
        out["next_slab"] = {"slab": g["next"]["label"], "extra_net_sales_needed": inr(g["next"]["extra_sales"]), "net_sales_level_required_for_slab": inr(g["actual"] + g["next"]["extra_sales"]), "new_pool": inr(g["next"]["new_pool"]), "extra_pool": inr(g["next"]["extra_pool"]), "extra_salesperson_share": inr(g["next"]["extra_sp_share"])} if g["next"] else "already in top slab (0.90%)"
        return out

    if name == "forecast":
        col = f"{NEXT_FY} Projected Net Sales (INR)"
        r = agent.tool_forecast(ent)
        if r is None:
            tot, last = agent.fc[col].sum(), agent.fc["FY 2025-26 Actual Net Sales (INR)"].sum()
            return {"scope": "all salespeople (manager-direct sales excluded)", f"{NEXT_FY}_projection": inr(tot), "FY 2025-26_actual": inr(last), "growth": f"{tot / last - 1:+.1%}",
                    "by_manager_team": [{"manager": x["Manager Name"], "projection": inr(x[col]), "growth": f"{x['Growth vs FY 2025-26 %']:+.1%}"} for _, x in agent.mfc.iterrows()]}
        out = {"name": ent[1], f"{NEXT_FY}_projection": inr(r[col]), "growth_vs_FY 2025-26": f"{r['Growth vs FY 2025-26 %']:+.1%}", "FY 2025-26_actual": inr(r["FY 2025-26 Actual Net Sales (INR)"])}
        if ent[0] == "sp":
            out.update({f"{fy}_actual": inr(r[f"{fy} Actual Net Sales (INR)"]) for fy in FYS[:2]}, trend_r_squared=f"{r['Trend R-squared']:.2f}")
        return out

    if name == "rank":
        lv = {"salesperson": "sp", "manager": "mgr"}.get(a["level"], a["level"])
        n = max(1, min(int(a.get("n") or 5), 20))
        g = agent.tool_rank(lv, a["metric"], period, n, a.get("order") == "bottom")
        f = pct if a["metric"] == "attainment" else inr
        ctx["chart"] = {"kind": "bar", "x": list(g.index), "y": [float(v) for v in g.values], "title": f"{a['order'] if a.get('order') else 'top'} {n} {a['level']} by {a['metric']} - {period['label']}"}
        return {"period": period["label"], "ranking": [{"rank": i, "name": k, a["metric"]: f(v)} for i, (k, v) in enumerate(g.items(), 1)]}

    if name == "manager_eligibility":
        d = agent._filter_period(agent.mt, period)
        if ent:
            d = d[d["Manager Code"] == ent[2]]
        g = d.groupby("Manager Name").agg(months=("Month", "count"), eligible=("Manager Share Eligible?", lambda s: (s == "Yes").sum()))
        agent._log("manager_eligibility", {"period": period["label"]}, f"{len(g)} managers")
        return {"period": period["label"], "rule": "both individual and territory attainment >= 80% in the month", "managers": [{"manager": k, "eligible_months": f"{int(r['eligible'])} of {int(r['months'])}"} for k, r in g.iterrows()]}

    if name == "incentive_policy":
        agent._log("policy_lookup", {}, "policy text")
        return {"policy": agent.POLICY}
    raise ValueError(f"Unknown tool {name}")


def system_prompt(agent: SalesAgent, persona) -> str:
    who = (f"The user is {persona[1]} ({'a salesperson' if persona[0] == 'sp' else 'a manager'}); 'my', 'me' and 'I' refer to them." if persona else
           "You do not know who the user is. If a question needs a specific person ('my target', 'my incentive', 'what do I need for the next slab') and no name or code was given in the conversation, "
           "ask ONE short follow-up question for their name or salesperson code before calling any tool. Once they tell you, remember it for the rest of the conversation.")
    return ("You are 'Sales Assistant', a friendly, sharp sales coach for a FMCG company's sales team. You help with sales, targets and achievement, incentives, manager eligibility and forecasts.\n\n"
            "HOW TO ANSWER (style):\n"
            "- Sound like a helpful colleague, not a report. Open with a one-line headline that answers the question directly (e.g. 'You hit **120.3%** of target in FY 2025-26 - nicely done! 🎉').\n"
            "- Then 2-5 short bullets with the key figures, **bolding** the numbers that matter. Never paste raw field names or long tables.\n"
            "- Add one 'What this means' insight line in plain words (momentum, strength, risk, comparison) and, when useful, one practical tip or next step.\n"
            "- Tone: celebrate wins, be encouraging and constructive on misses (no blame). Use at most 2-3 emojis such as 🎯 📈 ⚠️ 💰 ✅, never in every line.\n"
            "- Mention the period the figures cover. Keep it under about 120 words unless asked for detail. End with ONE short, specific follow-up question or offer.\n"
            "- Never mention tools, APIs, JSON, prompts or 'the data returned'. Say 'based on the sales records' if you need a source.\n\n"
            "ACCURACY RULES:\n"
            "- Always call the data tools for any figure; never use memory or guess. Use numbers exactly as the tools return them: do not recompute, round, convert units or invent percentages, totals or differences. "
            "Insights may only compare figures the tools already gave (e.g. 'higher than', 'just short of') without stating new numbers.\n"
            "- NAMES: accept full names, first names or codes. If a name is missing, only a surname (several people share surnames), misspelt, or a tool says it matches several people or none, "
            "ask a short, friendly question (offer the matching options when there are any) instead of guessing. If another tool error occurs, fix the arguments or explain what is missing.\n"
            "- Greet back warmly for small talk; politely steer unrelated questions back to sales topics.\n\n"
            f"CONTEXT: Data covers {FYS[0]} to {FYS[-1]} (Indian FY, Apr-Mar); the latest month is {agent.latest_month.strftime('%B %Y')}; currency INR (crore/lakh). All months in the data are complete, so never talk about days remaining in a month. {who}\n"
            f"Salespeople: {', '.join(f'{n} ({c})' for n, c in agent.people.items())}. Managers: {', '.join(f'{n} ({c})' for n, c in agent.managers.items())}. Regions: {', '.join(agent.dims['region'][1])}.")


def llm_agent(question: str, history: list[dict], agent: SalesAgent, cfg: dict, persona=None, max_rounds: int = 6) -> dict:
    """Tool-calling loop. history = prior [{'role','content'}] chat messages."""
    agent.trace = []
    ctx = {"chart": None}
    msgs = [{"role": "system", "content": system_prompt(agent, persona)}] + [{"role": m["role"], "content": m["content"][:800]} for m in history[-6:]] + [{"role": "user", "content": question}]
    evidence, final = [], None
    for _ in range(max_rounds):
        m = llm_complete(cfg, msgs, TOOLS)
        calls = m.get("tool_calls")
        if not calls:
            final = (m.get("content") or "").strip()
            break
        msgs.append(m)
        for c in calls:
            try:
                res = json.dumps(run_tool(agent, c["function"]["name"], json.loads(c["function"].get("arguments") or "{}"), ctx), default=str, ensure_ascii=False)
            except Exception as e:
                res = json.dumps({"error": str(e)})
            evidence.append(res)
            msgs.append({"role": "tool", "tool_call_id": c.get("id", ""), "name": c["function"]["name"], "content": res})
    if not final:
        raise RuntimeError("The model did not produce a final answer")
    allowed = _numbers(" ".join(evidence + [question] + [m["content"] for m in history if m["role"] == "user"]))
    unseen = {n for n in _numbers(final) - allowed if not (n == int(n) and (n <= 31 or 2020 <= n <= 2030))}
    return {"answer": final, "trace": agent.trace, "chart": ctx["chart"], "ungrounded": bool(unseen), "unseen": sorted(unseen), "tool_calls": len(evidence)}
