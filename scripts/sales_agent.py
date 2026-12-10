"""Sales Assistant - an agentic AI for the sales team.

Architecture (plan -> act -> observe -> answer):
  1. PERCEIVE  - parse the question into intent + entities (people, period, dimension, metric).
  2. PLAN      - choose one or more tools (a small, auditable tool set over the validated data model).
  3. ACT       - run the tools; every call and its result is recorded in a visible trace.
  4. ANSWER    - compose a grounded answer from the tool outputs (optionally polished by an LLM that is
                 forbidden from adding any number that is not in the tool results).

It works fully offline (rule-based planner). If OPENAI_API_KEY (or AZURE_OPENAI_* ) is set, the answer is
additionally rewritten by an LLM using ONLY the tool results as evidence.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from fmcg_core import FYS, NET, NEXT_FY, SP_SHARE, MGR_SHARE, incentive_rate, manager_scorecard

MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
TIER_BOUNDS = [(0.8, 0.005, "80%-<90% tier (0.50%)"), (0.9, 0.007, "90%-100% tier (0.70%)"), (1.0000001, 0.009, ">100% tier (0.90%)")]


def inr(x: float) -> str:
    a = abs(x)
    s = "-" if x < 0 else ""
    if a >= 1e7:
        return f"{s}₹{a / 1e7:,.2f} cr"
    if a >= 1e5:
        return f"{s}₹{a / 1e5:,.2f} lakh"
    return f"{s}₹{a:,.0f}"


def pct(x: float, d=1) -> str:
    return f"{x:.{d}%}"


@dataclass
class ToolCall:
    tool: str
    args: dict
    summary: str


@dataclass
class Reply:
    answer: str
    trace: list[ToolCall] = field(default_factory=list)
    table: pd.DataFrame | None = None
    chart: dict | None = None  # {"kind": "bar"|"line", "x": [...], "y": [...], "title": str}
    followups: list[str] = field(default_factory=list)
    unknown: bool = False


class SalesAgent:
    def __init__(self, model: dict):
        self.m = model
        self.s, self.inc, self.mt = model["sales"], model["incentive"], model["manager_targets"]
        self.fc, self.mfc, self.sp = model["forecast"], model["manager_forecast"], model["salespeople"]
        self.latest_month = self.s["Month"].max()
        self.latest_fy = FYS[-1]
        self.people = {r["Sales Person Name"]: r["Sales Person Code"] for _, r in self.sp.iterrows()}
        self.managers = {r["Manager Name"]: r["Manager Code"] for _, r in self.sp.drop_duplicates("Manager Code").iterrows()}
        self.dims = {
            "region": ("Region", self.s["Region"].unique().tolist()),
            "channel": ("Sales Channel", self.s["Sales Channel"].unique().tolist()),
            "segment": ("Product Segment", self.s["Product Segment"].unique().tolist()),
            "brand": ("Brand", self.s["Brand"].unique().tolist()),
            "state": ("State/Country", self.s["State/Country"].unique().tolist()),
        }
        self.customers = self.s[["Customer Code", "Customer Name"]].drop_duplicates()
        self.trace: list[ToolCall] = []

    # ------------------------------------------------------------------ perception
    def _find_person(self, q: str):
        ql = q.lower()
        for name, code in self.people.items():
            if name.lower() in ql or code.lower() in ql or re.search(rf"\b{name.split()[0].lower()}\b", ql):
                return ("sp", name, code)
        return None

    def _find_people(self, q: str):
        ql, out = q.lower(), []
        for name, code in self.people.items():
            if name.lower() in ql or re.search(rf"\b{code.lower()}\b", ql) or re.search(rf"\b{name.split()[0].lower()}\b", ql):
                out.append(("sp", name, code))
        for name, code in self.managers.items():
            if name.lower() in ql or re.search(rf"\b{code.lower()}\b", ql) or re.search(rf"\b{name.split()[0].lower()}\b", ql):
                out.append(("mgr", name, code))
        return out

    def _period(self, q: str):
        ql = q.lower()
        # month + year
        m = re.search(r"\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b[\s,'-]*((?:20)?\d{2})?\b", ql)
        if m and (m.group(2) or m.group(1) != "may"):
            mon = MONTHS[m.group(1)[:3]]
            yr = m.group(2)
            if yr:
                yr = int(yr) + (2000 if int(yr) < 100 else 0)
            else:
                yr = None
            if yr is None:
                # latest occurrence of that month in the data
                cands = sorted(m_ for m_ in self.s["Month"].unique() if pd.Timestamp(m_).month == mon)
                ts = pd.Timestamp(cands[-1])
            else:
                ts = pd.Timestamp(year=yr, month=mon, day=1)
            if ts in set(pd.to_datetime(self.s["Month"].unique())):
                return {"month": ts, "fy": None, "label": ts.strftime("%b-%Y")}
        m = re.search(r"(?:fy\s*)?(20\d{2})\s*[-/]\s*(\d{2,4})", ql)
        if m:
            y1 = int(m.group(1)); fy = f"FY {y1}-{str(y1 + 1)[-2:]}"
            if fy in FYS:
                return {"month": None, "fy": fy, "label": fy}
        m = re.search(r"\bfy\s*'?(\d{2})\b", ql)
        if m:
            y2 = 2000 + int(m.group(1)); fy = f"FY {y2 - 1}-{str(y2)[-2:]}"
            if fy in FYS:
                return {"month": None, "fy": fy, "label": fy}
        if re.search(r"last month|previous month", ql):
            ts = self.latest_month - pd.DateOffset(months=1)
            return {"month": ts, "fy": None, "label": ts.strftime("%b-%Y")}
        if re.search(r"this month|current month|latest month|\bmtd\b", ql):
            return {"month": self.latest_month, "fy": None, "label": self.latest_month.strftime("%b-%Y") + " (latest month in data)"}
        if re.search(r"last (financial )?year|previous (financial )?year|last fy", ql):
            return {"month": None, "fy": FYS[-2], "label": FYS[-2]}
        if re.search(r"this (financial )?year|current (financial )?year|this fy|\bytd\b", ql):
            return {"month": None, "fy": self.latest_fy, "label": self.latest_fy + " (latest FY)"}
        return {"month": None, "fy": None, "label": "FY 2023-24 to FY 2025-26 (all periods)"}

    def _dim(self, q: str):
        ql = q.lower()
        hits = []
        for key, (col, vals) in self.dims.items():
            for v in vals:
                if re.search(rf"\b{re.escape(v.lower())}\b", ql):
                    hits.append((col, v))
        for _, r in self.customers.iterrows():
            if r["Customer Code"].lower() in ql or r["Customer Name"].lower() in ql:
                hits.append(("Customer Code", r["Customer Code"]))
        return hits

    # ------------------------------------------------------------------ tools
    def _log(self, tool, args, summary):
        self.trace.append(ToolCall(tool, args, summary))

    @staticmethod
    def _filter_period(df, period, month_col="Month", fy_col="Financial Year"):
        if period["month"] is not None:
            return df[df[month_col] == period["month"]]
        if period["fy"]:
            return df[df[fy_col] == period["fy"]]
        return df

    def tool_sales(self, period, entity=None, dims=None, by=None):
        df = self._filter_period(self.s, period)
        if entity:
            kind, name, code = entity
            df = df[df["Sales Person Code"] == code] if kind == "sp" else df[df["Manager Code"] == code]
        for col, v in dims or []:
            df = df[df[col] == v]
        res = {"net_sales": df[NET].sum(), "gross": df["Total Gross Value (INR)"].sum(), "lines": len(df), "discount_pct": df["Discount (INR)"].sum() / max(df["Taxable Value (INR)"].sum(), 1)}
        if by:
            res["breakdown"] = df.groupby(by)[NET].sum().sort_values(ascending=False)
        self._log("get_sales", {"period": period["label"], "entity": entity[1] if entity else None, "filters": dims, "group_by": by}, f"net sales {inr(res['net_sales'])}, {res['lines']:,} lines")
        return res

    def tool_target(self, period, entity):
        kind, name, code = entity
        if kind == "sp":
            d = self._filter_period(self.inc[self.inc["Sales Person Code"] == code], period)
            t, a = d["Monthly Sales Target (INR)"].sum(), d["Actual Net Sales (INR)"].sum()
            res = {"target": t, "actual": a, "ach": a / t if t else np.nan, "months": len(d), "months_ge100": int((d["Target Achievement %"] > 1).sum()), "months_nil": int((d["Incentive Rate %"] == 0).sum())}
        else:
            d = self._filter_period(self.mt[self.mt["Manager Code"] == code], period)
            res = {"ind_target": d["Manager Individual Target (INR)"].sum(), "ind_actual": d["Manager Individual Actual (INR)"].sum(), "terr_target": d["Territory Monthly Target (INR)"].sum(), "terr_actual": d["Territory Actual Net Sales (INR)"].sum(), "months": len(d), "eligible_months": int((d["Manager Share Eligible?"] == "Yes").sum())}
            res["ind_ach"], res["terr_ach"] = res["ind_actual"] / res["ind_target"], res["terr_actual"] / res["terr_target"]
        self._log("get_target_attainment", {"entity": name, "period": period["label"]}, json.dumps({k: (round(float(v), 3) if isinstance(v, (float, np.floating)) else v) for k, v in res.items()}, default=str))
        return res

    def tool_incentive(self, period, entity):
        kind, name, code = entity
        if kind == "sp":
            d = self._filter_period(self.inc[self.inc["Sales Person Code"] == code], period)
            res = {"pool": d["Total Incentive Pool (INR)"].sum(), "sp_share": d["Salesperson Share (80%) (INR)"].sum(), "mgr_paid": d["Manager Share (20%) (INR)"].sum(), "mgr_unpaid": d["Unpaid Manager Share (INR)"].sum(), "months": len(d), "by_month": d}
            res["payout"] = res["sp_share"]
        else:
            d = self._filter_period(self.inc[self.inc["Manager Code"] == code], period)
            res = {"pool": d["Total Incentive Pool (INR)"].sum(), "mgr_paid": d["Manager Share (20%) (INR)"].sum(), "mgr_unpaid": d["Unpaid Manager Share (INR)"].sum(), "team_sp_share": d["Salesperson Share (80%) (INR)"].sum(), "months": d["Month"].nunique(), "by_month": d}
            res["payout"] = res["mgr_paid"]
        self._log("get_incentive", {"entity": name, "period": period["label"]}, f"entitled payout {inr(res['payout'])}, pool {inr(res['pool'])}")
        return res

    def tool_gap_to_tier(self, entity, month):
        kind, name, code = entity
        row = self.inc[(self.inc["Sales Person Code"] == code) & (self.inc["Month"] == month)].iloc[0]
        a, t, ach, rate = row["Actual Net Sales (INR)"], row["Monthly Sales Target (INR)"], row["Target Achievement %"], row["Incentive Rate %"]
        nxt = next(((b, r, lab) for b, r, lab in TIER_BOUNDS if ach < b), None)
        res = {"month": month, "actual": a, "target": t, "ach": ach, "rate": rate, "pool": row["Total Incentive Pool (INR)"], "mgr_eligible": row["Manager Share Eligible?"], "next": None}
        if nxt:
            need = nxt[0] * t - a
            if nxt[0] > 1:
                need = t - a + 1
            new_pool = nxt[1] * (a + need)
            res["next"] = {"label": nxt[2], "extra_sales": need, "new_rate": nxt[1], "new_pool": new_pool, "extra_pool": new_pool - res["pool"], "extra_sp_share": (new_pool - res["pool"]) * SP_SHARE}
        self._log("gap_to_next_tier", {"salesperson": name, "month": month.strftime("%b-%Y")}, f"attainment {pct(ach)}, current rate {rate:.2%}, " + (f"needs {inr(res['next']['extra_sales'])} more for {res['next']['label']}" if res["next"] else "already in top tier"))
        return res

    def tool_forecast(self, entity=None):
        if entity and entity[0] == "sp":
            r = self.fc[self.fc["Sales Person Code"] == entity[2]].iloc[0]
        elif entity:
            r = self.mfc[self.mfc["Manager Code"] == entity[2]].iloc[0]
        else:
            r = None
        self._log("get_forecast", {"entity": entity[1] if entity else "company"}, "OLS projection read")
        return r

    def tool_rank(self, level, metric, period, n=5, ascending=False, dims=None):
        if level == "sp":
            d = self._filter_period(self.inc, period)
            if metric == "attainment":
                g = d.groupby("Sales Person Name")[["Actual Net Sales (INR)", "Monthly Sales Target (INR)"]].sum(); g["v"] = g.iloc[:, 0] / g.iloc[:, 1]
            elif metric == "incentive":
                g = d.groupby("Sales Person Name")[["Salesperson Share (80%) (INR)"]].sum().rename(columns={"Salesperson Share (80%) (INR)": "v"})
            else:
                g = d.groupby("Sales Person Name")[["Actual Net Sales (INR)"]].sum().rename(columns={"Actual Net Sales (INR)": "v"})
        elif level == "mgr":
            d = self._filter_period(self.mt, period)
            if metric == "attainment":
                g = d.groupby("Manager Name")[["Territory Actual Net Sales (INR)", "Territory Monthly Target (INR)"]].sum(); g["v"] = g.iloc[:, 0] / g.iloc[:, 1]
            elif metric == "incentive":
                di = self._filter_period(self.inc, period)
                g = di.groupby("Manager Name")[["Manager Share (20%) (INR)"]].sum().rename(columns={"Manager Share (20%) (INR)": "v"})
            else:
                g = d.groupby("Manager Name")[["Territory Actual Net Sales (INR)"]].sum().rename(columns={"Territory Actual Net Sales (INR)": "v"})
        else:
            d = self._filter_period(self.s, period)
            for col, v in dims or []:
                d = d[d[col] == v]
            key = {"customer": "Customer Name", "region": "Region", "channel": "Sales Channel", "segment": "Product Segment", "product": "Product Name", "brand": "Brand", "state": "State/Country"}[level]
            g = d.groupby(key)[[NET]].sum().rename(columns={NET: "v"})
        g = g.sort_values("v", ascending=ascending).head(n)
        self._log("rank", {"level": level, "metric": metric, "period": period["label"], "n": n, "ascending": ascending}, f"{len(g)} rows")
        return g["v"]

    # ------------------------------------------------------------------ policy
    POLICY = ("**Incentive policy (from the project's policy sheet)**\n"
              "- Net Sales = Taxable Value less Discount (GST excluded).\n"
              "- Monthly salesperson attainment = actual net sales / monthly target.\n"
              "- Slabs on attainment: **<80%: nil · 80% to <90%: 0.50% · 90%-100%: 0.70% · >100%: 0.90%** of the salesperson's net sales.\n"
              "- The pool is split **80% salesperson / 20% manager**. The manager's 20% is paid only if the manager reaches **≥80% of the individual target AND ≥80% of the territory target** in that month; otherwise it is unpaid.\n"
              "- Manager individual actual = Manager-Direct sales; territory actual = all sales of the manager's territory.\n"
              "- FY 2026-27 projection = OLS linear regression on a salesperson's annual net sales FY 2023-24 to FY 2025-26.")

    # ------------------------------------------------------------------ main entry
    def ask(self, question: str, persona: tuple | None = None) -> Reply:
        self.trace = []
        q = question.strip()
        ql = q.lower()
        people = self._find_people(q)
        entity = people[0] if people else None
        if persona and re.search(r"\b(my|me|mine|i)\b", ql) and not entity:
            entity = persona
        period = self._period(q)
        dims = self._dim(q)
        want = lambda *w: any(re.search(rf"\b{x}", ql) for x in w)

        if not q or want("help", "what can you do", "hello", "hi\\b"):
            return self._help()
        if want("how (is|are|do|does).*(incentive|slab|calculat)", "policy", "slab", "tier", "rule") and not entity and not want("top", "best"):
            if not want("need", "gap", "reach"):
                return Reply(self.POLICY, [ToolCall("policy_lookup", {}, "policy text")])
        if entity is None and want("eligib") and want("manager"):
            return self._manager_status_all(period)

        n = 5
        mn = re.search(r"\btop\s*(\d+)|\bbottom\s*(\d+)|\b(\d+)\s*(best|worst)", ql)
        if mn:
            n = int([g for g in mn.groups() if g and g.isdigit()][0])

        # a person-specific question without an identifiable person -> ask who
        if entity is None and not persona and not dims and want("target", "attain", "achiev", "incentive", "payout", "bonus", "slab", "forecast", "need", "gap", "how much", "performance", "doing", "sales", "sold") \
                and not want("top", "best", "highest", "worst", "bottom", "lowest", "rank", "leaderboard", "weakest", "strongest", "region", "channel", "segment", "brand", "customer", "product", "state", "company", "total", "overall", "policy", "growth", "trend", "eligib"):
            toks = set(re.findall(r"[a-z]+", ql))
            shared = [n for n in [*self.people, *self.managers] if n.split()[-1].lower() in toks]
            if shared:
                return Reply(f"I found more than one person with that name: {', '.join(shared)}. Which one do you mean? (full name or code, e.g. SP012)", self.trace, unknown=False)
            if re.search(r"\b(my|me|mine|i)\b", ql):
                return Reply("Sure - whose figures should I use? Please tell me your **name** or **salesperson code** (e.g. SP012).", self.trace)

        # ranking
        if want("top", "best", "highest", "worst", "bottom", "lowest", "rank", "leaderboard", "weakest", "strongest", "who (sold|sells)"):
            asc = want("worst", "bottom", "lowest", "weakest", "least")
            metric = "attainment" if want("attain", "achiev", "target") else "incentive" if want("incentive", "payout", "bonus") else "sales"
            level = ("mgr" if want("manager") else "sp" if want("sales ?person", "sales ?rep", "reps?", "people", "team", "performer", "employee", "seller") else
                     "customer" if want("customer", "account", "client") else "region" if want("region") else "channel" if want("channel") else "segment" if want("segment", "categor") else
                     "product" if want("product", "sku") else "brand" if want("brand") else "state" if want("state") else "sp")
            g = self.tool_rank(level, metric, period, n, asc, [d for d in dims if level not in ("region", "channel", "segment")])
            fmt = pct if metric == "attainment" else inr
            lab = {"sales": "net sales", "attainment": "target attainment", "incentive": "incentive"}[metric]
            lines = [f"{i}. **{k}** - {fmt(v)}" for i, (k, v) in enumerate(g.items(), 1)]
            ans = f"**{'Bottom' if asc else 'Top'} {len(g)} by {lab}** ({period['label']}):\n" + "\n".join(lines)
            return Reply(ans, self.trace, g.rename(lab).to_frame().assign(**{lab: lambda d: d[lab]}), {"kind": "bar", "x": list(g.index), "y": [float(v) for v in g.values], "title": f"{lab} - {period['label']}"}, ["Show the same for FY 2024-25", "Who is below 80% attainment?"])

        # gap to next tier / what do I need
        if entity and entity[0] == "sp" and want("need", "gap", "reach", "next (slab|tier)", "move to", "to (get|earn)", "how much more", "short of", "what.*to hit", "required"):
            month = period["month"] or self.latest_month
            g = self.tool_gap_to_tier(entity, month)
            lines = [f"**{entity[1]} - {month.strftime('%b-%Y')}**: net sales {inr(g['actual'])} vs target {inr(g['target'])} = **{pct(g['ach'])}** → current slab rate **{g['rate']:.2%}**, incentive pool {inr(g['pool'])}."]
            if g["next"]:
                nx = g["next"]
                lines.append(f"To reach the **{nx['label']}** you need **{inr(nx['extra_sales'])} more net sales** this month. The higher rate applies to *all* of the month's sales, so the pool would rise to {inr(nx['new_pool'])} (**+{inr(nx['extra_pool'])}**; salesperson's 80% = **+{inr(nx['extra_sp_share'])}**).")
            else:
                lines.append("Already in the top (>100%) slab - the maximum 0.90% rate applies.")
            lines.append(f"Manager 20% share for this month: {'payable (manager passed both 80% tests)' if g['mgr_eligible'] == 'Yes' else 'NOT payable - the manager missed the 80% individual/territory gate, so it is forfeited'}.")
            return Reply("\n\n".join(lines), self.trace, followups=[f"Incentive for {entity[1]} in FY 2025-26", f"{entity[1]} forecast"])

        # forecast
        if want("forecast", "project", "next year", "fy ?2026", "fy ?27", "predict", "expected"):
            r = self.tool_forecast(entity)
            if r is None:
                tot = self.fc[f"{NEXT_FY} Projected Net Sales (INR)"].sum(); last = self.fc["FY 2025-26 Actual Net Sales (INR)"].sum()
                lines = [f"**FY 2026-27 salesperson net sales projection (OLS): {inr(tot)}** vs {inr(last)} in FY 2025-26 ({tot / last - 1:+.1%}).", "By manager team:"] + [f"- {x['Manager Name']}: {inr(x[f'{NEXT_FY} Projected Net Sales (INR)'])} ({x['Growth vs FY 2025-26 %']:+.1%})" for _, x in self.mfc.iterrows()]
                lines.append("_Note: manager-direct sales (~₹8.4 cr/yr, flat) are excluded, as in the project's roll-up. Only 3 annual points per rep, so treat as a trend baseline._")
                return Reply("\n".join(lines), self.trace, self.mfc[["Manager Name", f"{NEXT_FY} Projected Net Sales (INR)"]].set_index("Manager Name"))
            if entity[0] == "sp":
                a = [r[f"{fy} Actual Net Sales (INR)"] for fy in FYS]
                ans = (f"**{entity[1]}** - FY 2026-27 projection **{inr(r[f'{NEXT_FY} Projected Net Sales (INR)'])}** ({r['Growth vs FY 2025-26 %']:+.1%} vs FY 2025-26).\n"
                       f"Annual net sales: {' → '.join(inr(v) for v in a)}. OLS slope {inr(r['OLS Slope (INR/year)'])}/yr, R² {r['Trend R-squared']:.2f} ({'reliable trend' if r['Trend R-squared'] >= .7 else 'weak trend - use with caution'}).")
                return Reply(ans, self.trace, chart={"kind": "bar", "x": FYS + [NEXT_FY], "y": a + [float(r[f'{NEXT_FY} Projected Net Sales (INR)'])], "title": f"{entity[1]} - actual and projected"})
            ans = f"**{entity[1]}'s team** - FY 2026-27 projection **{inr(r[f'{NEXT_FY} Projected Net Sales (INR)'])}** ({r['Growth vs FY 2025-26 %']:+.1%} vs {inr(r['FY 2025-26 Actual Net Sales (INR)'])} in FY 2025-26)."
            return Reply(ans, self.trace)

        # manager status / eligibility
        if entity and entity[0] == "mgr" and (want("eligib", "status", "performance", "target", "attain", "achiev", "incentive", "share", "payout")):
            t = self.tool_target(period, entity)
            i = self.tool_incentive(period, entity)
            ans = (f"**{entity[1]}** ({period['label']})\n- Individual (manager-direct): {inr(t['ind_actual'])} vs {inr(t['ind_target'])} = **{pct(t['ind_ach'])}**\n"
                   f"- Territory: {inr(t['terr_actual'])} vs {inr(t['terr_target'])} = **{pct(t['terr_ach'])}**\n"
                   f"- Months passing both 80% tests: **{t['eligible_months']} of {t['months']}**\n"
                   f"- 20% manager share paid: **{inr(i['mgr_paid'])}**; forfeited: {inr(i['mgr_unpaid'])}")
            band = "above 100% on both" if t["ind_ach"] > 1 and t["terr_ach"] > 1 else "below 80%" if min(t["ind_ach"], t["terr_ach"]) < .8 else "in the 80%-100% band"
            return Reply(ans + f"\n- Overall status: **{band}**.", self.trace, followups=["Which managers are eligible?", f"{entity[1]} forecast"])

        # incentive
        if want("incentive", "payout", "bonus", "commission", "earn", "slab"):
            if entity is None:
                d = self._filter_period(self.inc, period)
                ans = (f"**Incentive - {period['label']}**: pool **{inr(d['Total Incentive Pool (INR)'].sum())}**; salesperson share (80%) {inr(d['Salesperson Share (80%) (INR)'].sum())}; manager share paid {inr(d['Manager Share (20%) (INR)'].sum())}; unpaid manager share {inr(d['Unpaid Manager Share (INR)'].sum())}.")
                self._log("get_incentive", {"entity": "company", "period": period["label"]}, "aggregated")
                return Reply(ans, self.trace)
            r = self.tool_incentive(period, entity)
            if entity[0] == "sp":
                d = r["by_month"]
                tiers = d["Incentive Tier"].value_counts()
                ans = (f"**{entity[1]}** ({period['label']}): salesperson incentive (80% share) **{inr(r['sp_share'])}** from a pool of {inr(r['pool'])} across {r['months']} month(s).\n"
                       f"Slab mix: " + ", ".join(f"{k}: {v}" for k, v in tiers.items()) + ".\n"
                       f"Manager's 20% on this pool: {inr(r['mgr_paid'])} paid, {inr(r['mgr_unpaid'])} unpaid.")
                if r["months"] == 1:
                    row = d.iloc[0]
                    ans += f"\n\nCalculation: attainment {pct(row['Target Achievement %'])} → rate {row['Incentive Rate %']:.2%} × net sales {inr(row['Actual Net Sales (INR)'])} = pool {inr(row['Total Incentive Pool (INR)'])}; 80% = {inr(row['Salesperson Share (80%) (INR)'])}."
                return Reply(ans, self.trace, chart=None, followups=[f"What does {entity[1]} need to reach the next slab?", f"{entity[1]} attainment"])
            ans = f"**{entity[1]}** ({period['label']}): manager share earned **{inr(r['mgr_paid'])}**; forfeited {inr(r['mgr_unpaid'])} (eligibility gate not met). Team pool {inr(r['pool'])}."
            return Reply(ans, self.trace)

        # target / attainment
        if entity and want("target", "attain", "achiev", "quota", "performance", "how (is|am|are).*doing", "vs"):
            t = self.tool_target(period, entity)
            if entity[0] == "sp":
                ans = (f"**{entity[1]}** ({period['label']}): net sales **{inr(t['actual'])}** vs target {inr(t['target'])} → **{pct(t['ach'])}** attainment "
                       f"({'above' if t['ach'] > 1 else 'below'} target by {inr(abs(t['actual'] - t['target']))}).\n"
                       f"Over {t['months']} month(s): {t['months_ge100']} at >100%, {t['months_nil']} with no incentive (<80%).")
                d = self._filter_period(self.inc[self.inc["Sales Person Code"] == entity[2]], period)
                chart = {"kind": "line", "x": [x.strftime("%b-%y") for x in d["Month"]], "y": [float(v) * 100 for v in d["Target Achievement %"]], "title": f"{entity[1]} monthly attainment %"} if len(d) > 1 else None
                return Reply(ans, self.trace, chart=chart, followups=[f"Incentive for {entity[1]}", f"What does {entity[1]} need to reach the next slab?"])
            return self.ask(q + " status") if False else Reply(f"**{entity[1]}** ({period['label']}): individual {pct(t['ind_ach'])}, territory {pct(t['terr_ach'])}; eligible months {t['eligible_months']}/{t['months']}.", self.trace)

        if want("below 80", "no incentive", "under 80", "missed target", "underperform", "behind target"):
            d = self._filter_period(self.inc, period).groupby("Sales Person Name")[["Actual Net Sales (INR)", "Monthly Sales Target (INR)"]].sum()
            d["ach"] = d.iloc[:, 0] / d.iloc[:, 1]
            low = d[d["ach"] < 0.8].sort_values("ach")
            self._log("filter_attainment", {"threshold": 0.8, "period": period["label"]}, f"{len(low)} below 80%")
            ans = f"**Salespeople below 80% attainment ({period['label']}):** " + (", ".join(f"{k} ({pct(v)})" for k, v in low["ach"].items()) if len(low) else "none")
            return Reply(ans, self.trace)

        # sales / revenue / growth
        if want("sales", "revenue", "sold", "turnover", "growth", "trend", "grew", "decline", "compare", "net sales", "billing", "discount", "overdue", "collection"):
            if want("growth", "trend", "grew", "decline", "fell", "yoy", "year on year", "over time") and not entity and not dims and want("regions?", "channels?", "segments?", "categor", "states?", "brands?"):
                key = ("Region" if want("regions?") else "Sales Channel" if want("channels?") else "Product Segment" if want("segments?", "categor") else "State/Country" if want("states?") else "Brand")
                t = self.s.pivot_table(index=key, columns="Financial Year", values=NET, aggfunc="sum")[FYS]
                t["chg"] = t[FYS[2]] / t[FYS[0]] - 1
                t["last"] = t[FYS[2]] / t[FYS[1]] - 1
                t = t.sort_values("chg")
                self._log("get_sales", {"group_by": [key, "Financial Year"]}, f"{len(t)} members")
                ans = f"**{key} net sales change, FY 2023-24 → FY 2025-26** (latest year in brackets):\n" + "\n".join(f"- **{k}**: {inr(r[FYS[0]])} → {inr(r[FYS[2]])} = {r['chg']:+.1%} ({r['last']:+.1%} in FY 2025-26)" for k, r in t.iterrows())
                return Reply(ans, self.trace, chart={"kind": "bar", "x": list(t.index), "y": [float(v) * 100 for v in t["chg"]], "title": f"{key} - 2-year change %"})
            if len(people) >= 2 and want("compare", "vs", "versus", "and"):
                rows = []
                for p in people[:3]:
                    r = self.tool_sales(period, p, dims)
                    rows.append({"Name": p[1], "Net sales": r["net_sales"]})
                df = pd.DataFrame(rows).set_index("Name")
                ans = f"**Comparison ({period['label']})**\n" + "\n".join(f"- {k}: {inr(v)}" for k, v in df["Net sales"].items())
                return Reply(ans, self.trace, df, {"kind": "bar", "x": list(df.index), "y": [float(v) for v in df["Net sales"]], "title": "Net sales"})
            if want("growth", "trend", "grew", "decline", "yoy", "year on year", "over time"):
                d = self.s
                if entity:
                    d = d[d["Sales Person Code"] == entity[2]] if entity[0] == "sp" else d[d["Manager Code"] == entity[2]]
                for col, v in dims:
                    d = d[d[col] == v]
                ser = d.groupby("Financial Year")[NET].sum().reindex(FYS)
                self._log("get_sales", {"group_by": "Financial Year", "entity": entity[1] if entity else None, "filters": dims}, f"{len(ser)} FY values")
                g = ser.pct_change().dropna()
                scope = (entity[1] if entity else "Company") + (f" · {', '.join(v for _, v in dims)}" if dims else "")
                ans = f"**{scope} - net sales by FY:** " + " → ".join(f"{fy}: {inr(v)}" for fy, v in ser.items()) + f".\nGrowth: " + ", ".join(f"{k}: {v:+.1%}" for k, v in g.items()) + f". 2-year CAGR {(ser.iloc[-1] / ser.iloc[0]) ** 0.5 - 1:+.1%}."
                return Reply(ans, self.trace, chart={"kind": "bar", "x": FYS, "y": [float(v) for v in ser.values], "title": f"{scope} net sales"})
            if want("overdue", "collection", "payment"):
                d = self._filter_period(self.s, period)
                if entity:
                    d = d[d["Sales Person Code"] == entity[2]] if entity[0] == "sp" else d[d["Manager Code"] == entity[2]]
                g = d.groupby("Payment Status")["Total Gross Value (INR)"].sum()
                self._log("get_collections", {"period": period["label"], "entity": entity[1] if entity else None}, "payment status split")
                return Reply(f"**Billing by payment status ({period['label']}):** " + ", ".join(f"{k}: {inr(v)} ({v / g.sum():.0%})" for k, v in g.items()) + ".", self.trace)
            by = "Month" if period["fy"] and not entity and not dims and want("month") else None
            r = self.tool_sales(period, entity, dims, by)
            scope = ", ".join(x for x in [entity[1] if entity else "", *[v for _, v in dims]] if x) or "Company"
            ans = f"**{scope} - {period['label']}:** net sales **{inr(r['net_sales'])}** (gross billing {inr(r['gross'])}), {r['lines']:,} invoice lines, discount {pct(r['discount_pct'])} of taxable value."
            if entity and entity[0] == "sp":
                d = self.inc[self.inc["Sales Person Code"] == entity[2]]
                tg = self._filter_period(d, period)
                ans += f" Target {inr(tg['Monthly Sales Target (INR)'].sum())} → attainment {pct(tg['Actual Net Sales (INR)'].sum() / tg['Monthly Sales Target (INR)'].sum())}."
            return Reply(ans, self.trace, followups=["How is that vs last year?", "Top 5 customers"])

        if entity:
            # bare person/manager question -> scorecard
            return self.ask(f"{entity[1]} target attainment and incentive {period['label'] if period['fy'] else ''}", persona)
        return self._help(unknown=True)

    def _manager_status_all(self, period):
        ms = manager_scorecard(self.m)
        d = self._filter_period(self.mt, period)
        g = d.groupby("Manager Name").agg(months=("Month", "count"), eligible=("Manager Share Eligible?", lambda s: (s == "Yes").sum()))
        self._log("manager_eligibility", {"period": period["label"]}, "eligibility by manager")
        lines = [f"- **{k}**: eligible in {int(r['eligible'])} of {int(r['months'])} months" for k, r in g.iterrows()]
        return Reply(f"**Manager share eligibility ({period['label']})** (needs ≥80% individual AND ≥80% territory each month):\n" + "\n".join(lines), self.trace)

    def _help(self, unknown=False):
        head = "I couldn't map that to a sales question. " if unknown else "Hi! I'm the Sales Assistant. "
        return Reply(head + "I can answer questions about **sales, targets/attainment, incentives, manager eligibility and forecasts** using the validated data (FY 2023-24 to FY 2025-26).\n\nTry:\n"
                     "- *What were Karan Kumar's sales in FY 2025-26?*\n- *What is Simran Singh's target attainment?*\n- *How much incentive did Rahul Reddy earn in March 2026?*\n"
                     "- *What does Sneha Shah need to reach the next slab this month?*\n- *Is Rohit Mehta eligible for the manager share?*\n- *Top 5 customers* / *worst performing salespeople*\n"
                     "- *Forecast for Pooja Nair* / *FY 2026-27 projection*\n- *How is the incentive calculated?*", self.trace, unknown=unknown)


# ---------------------------------------------------------------------- optional LLM polish
def env_llm_config() -> dict | None:
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        return None
    return {"api_key": key, "base_url": os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"), "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini")}


def llm_complete(cfg: dict, messages: list[dict], tools: list[dict] | None = None, temperature: float = 0.2) -> dict:
    """Call any OpenAI-compatible /chat/completions endpoint (Gemini, Groq, xAI Grok, OpenRouter, ...); returns the raw assistant message."""
    import time

    import requests

    body = {"model": cfg["model"], "temperature": temperature, "messages": messages}
    if tools:
        body["tools"] = tools
    for attempt in range(3):
        r = requests.post(cfg["base_url"].rstrip("/") + "/chat/completions", headers={"Authorization": f"Bearer {cfg['api_key']}"}, json=body, timeout=60)
        if r.status_code not in (429, 500, 503) or attempt == 2:
            break
        time.sleep(2 * (attempt + 1))
    if r.status_code != 200:
        raise RuntimeError(f"LLM API error {r.status_code}: {r.text[:200]}")
    return r.json()["choices"][0]["message"]


def llm_chat(cfg: dict, messages: list[dict], temperature: float = 0.2) -> str:
    return (llm_complete(cfg, messages, None, temperature).get("content") or "").strip()


def _numbers(text: str) -> set[float]:
    out = set()
    for tok in re.findall(r"\d[\d,]*\.?\d*", text):
        try:
            out.add(round(float(tok.replace(",", "").rstrip(".")), 6))
        except ValueError:
            pass
    return out


def llm_polish(question: str, reply: Reply, cfg: dict | None = None) -> str | None:
    """Rewrite the grounded answer in friendlier language; rejected if it contains any number not in the evidence."""
    cfg = cfg or env_llm_config()
    if not cfg or not cfg.get("api_key"):
        return None
    evidence = reply.answer + "\n\nTool trace:\n" + "\n".join(f"- {t.tool}({t.args}) -> {t.summary}" for t in reply.trace)
    out = llm_chat(cfg, [
        {"role": "system", "content": "You are a sales-team assistant. Rewrite the draft answer to be clear, friendly and concise for a salesperson. Use ONLY facts and numbers present in the draft and tool trace; never invent or change numbers. Keep markdown."},
        {"role": "user", "content": f"Question: {question}\n\nEvidence:\n{evidence}"}])
    unseen = {n for n in _numbers(out) - _numbers(evidence) if not (n == int(n) and n <= 10)}
    return None if unseen else out


def llm_rewrite(question: str, history: list[tuple[str, str]], agent: SalesAgent, cfg: dict) -> str:
    """Turn a vague or follow-up question into one the planner understands (e.g. 'what about Priya?')."""
    ctx = "\n".join(f"User: {q}\nAssistant: {a[:300]}" for q, a in history[-3:])
    sysmsg = ("You rewrite a sales team member's message into ONE standalone question for a sales analytics tool. Reply with the question only.\n"
              "Supported topics: sales, target attainment, incentive, gap to next incentive slab, manager share eligibility, forecast (FY 2026-27), rankings (top/worst N by sales, attainment or incentive for salespeople, managers, customers, regions, channels, segments, products, brands), growth by region/channel/segment, the incentive policy.\n"
              f"Salespeople: {', '.join(agent.people)}.\nManagers: {', '.join(agent.managers)}.\nData covers FY 2023-24 to FY 2025-26. Use period wording like 'FY 2025-26' or 'March 2026'.\n"
              "Resolve pronouns and omitted names from the conversation. If the message cannot be a sales question, return it unchanged.")
    return llm_chat(cfg, [{"role": "system", "content": sysmsg}, {"role": "user", "content": f"Conversation so far:\n{ctx or '(none)'}\n\nMessage: {question}"}], temperature=0).strip().strip('"')


if __name__ == "__main__":
    import sys

    from fmcg_core import build_model

    sys.stdout.reconfigure(encoding="utf-8")
    agent = SalesAgent(build_model())
    qs = sys.argv[1:] or ["What were Karan Kumar's sales in FY 2025-26?", "Simran Singh target attainment", "How much incentive did Rahul Reddy earn in March 2026?", "What does Sneha Shah need to reach the next slab this month?", "Is Rohit Mehta eligible for manager share?", "Top 5 customers", "worst performing salespeople by attainment", "Forecast for Pooja Nair", "FY 2026-27 projection", "How is the incentive calculated?", "East region sales growth", "Compare Priya Singh and Karan Kumar in FY 2025-26"]
    for q in qs:
        r = agent.ask(q)
        print("\nQ:", q, "\n" + r.answer, "\n  tools:", [t.tool for t in r.trace])

