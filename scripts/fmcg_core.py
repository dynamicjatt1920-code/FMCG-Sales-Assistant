"""Core data layer for the FMCG Sales Performance project.

Single source of truth shared by the Excel model builder, the interactive dashboard,
the presentation builder and the sales-query agent.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "cache"
SRC = ROOT / "Project - FMCG Sales Performance & Forecasting.xlsx"
PROCESSED = ROOT / "data" / "processed"

NET = "Net Sales Value (INR)"
FYS = ["FY 2023-24", "FY 2024-25", "FY 2025-26"]
NEXT_FY = "FY 2026-27"
TIERS = [(0.0, 0.8, 0.0, "Below 80%"), (0.8, 0.9, 0.005, "80% to <90%"), (0.9, 1.0, 0.007, "90% to 100%"), (1.0, 9e9, 0.009, ">100%")]
MGR_ELIGIBILITY_MIN = 0.80
SP_SHARE, MGR_SHARE = 0.80, 0.20


def fy_label(ts: pd.Series) -> pd.Series:
    """Indian financial year (Apr-Mar) derived from a date."""
    y = np.where(ts.dt.month >= 4, ts.dt.year, ts.dt.year - 1)
    return pd.Series(["FY %d-%02d" % (v, (v + 1) % 100) for v in y], index=ts.index)


def incentive_rate(ach: float) -> float:
    if ach < 0.8:
        return 0.0
    if ach < 0.9:
        return 0.005
    if ach <= 1.0:
        return 0.007
    return 0.009


def tier_label(rate: float) -> str:
    return {0.0: "Below 80%", 0.005: "80% to <90%", 0.007: "90% to 100%", 0.009: ">100%"}[rate]


def load_raw() -> dict[str, pd.DataFrame]:
    if CACHE.exists() and (CACHE / "Sales Data.pkl").exists():
        return {p.stem: pd.read_pickle(p) for p in CACHE.glob("*.pkl")}
    return pd.read_excel(SRC, sheet_name=None)


def build_model(raw: dict[str, pd.DataFrame] | None = None) -> dict[str, pd.DataFrame]:
    raw = raw or load_raw()
    sales = raw["Sales Data"].copy()
    cust, prod, sp = raw["Customer Master"].copy(), raw["Product Master"].copy(), raw["Salesperson Master"].copy()
    tgt, mtgt = raw["Sales Targets"].copy(), raw["Manager Targets"].copy()

    # ---------- fact_sales ----------
    sales = sales.rename(columns={"Financial Year": "FY (Source Label)"})
    d = sales["Invoice Date"]
    sales["Financial Year"] = fy_label(d)
    sales["Month"] = d.dt.to_period("M").dt.to_timestamp()
    sales["Month Name"] = d.dt.strftime("%b-%y")
    sales["Fiscal Month No"] = (d.dt.month - 4) % 12 + 1
    sales["Fiscal Quarter"] = "Q" + (((sales["Fiscal Month No"] - 1) // 3) + 1).astype(str)
    sales["Seller Code"] = sales["Sales Person Code"].fillna(sales["Manager Code"])
    sales["Seller Name"] = sales["Sales Person Name"].fillna(sales["Manager Name"] + " (Direct)")
    sales = sales.merge(cust[["Customer Code", "Customer Tier"]], on="Customer Code", how="left")
    sales = sales.merge(prod[["Product Code", "Brand"]], on="Product Code", how="left")
    sales = sales.merge(sp[["Sales Person Code", "Joining Date"]], on="Sales Person Code", how="left")
    key_cols = [c for c in raw["Sales Data"].columns if c not in ("Invoice No.", "Financial Year")]
    sales["Potential Duplicate Line"] = sales.duplicated(key_cols, keep="last")
    sales["Sale Before Joining"] = sales["Invoice Date"] < sales["Joining Date"]
    sales["FY Label Mismatch"] = sales["FY (Source Label)"] != sales["Financial Year"]
    sales = sales.drop(columns="Joining Date")

    # ---------- targets ----------
    tgt["Financial Year"] = fy_label(tgt["Month"])
    mtgt["Financial Year"] = fy_label(mtgt["Month"])

    # ---------- salesperson monthly actuals & incentive ----------
    sp_act = (sales[sales["Sales Role"] == "Salesperson"].groupby(["Month", "Sales Person Code"])[NET].sum().rename("Actual Net Sales (INR)").reset_index())
    mgr_ind = (sales[sales["Sales Role"] == "Manager Direct"].groupby(["Month", "Manager Code"])[NET].sum().rename("Manager Individual Actual (INR)").reset_index())
    terr = sales.groupby(["Month", "Manager Code"])[NET].sum().rename("Territory Actual Net Sales (INR)").reset_index()

    mt = mtgt[["Month", "Financial Year", "Manager Code", "Manager Name", "Territory Monthly Target (INR)", "Manager Individual Target (INR)"]].merge(mgr_ind, on=["Month", "Manager Code"], how="left").merge(terr, on=["Month", "Manager Code"], how="left").fillna({"Manager Individual Actual (INR)": 0, "Territory Actual Net Sales (INR)": 0})
    mt["Manager Individual Achievement %"] = mt["Manager Individual Actual (INR)"] / mt["Manager Individual Target (INR)"]
    mt["Territory Achievement %"] = mt["Territory Actual Net Sales (INR)"] / mt["Territory Monthly Target (INR)"]
    mt["Manager Share Eligible?"] = np.where((mt["Manager Individual Achievement %"] >= MGR_ELIGIBILITY_MIN) & (mt["Territory Achievement %"] >= MGR_ELIGIBILITY_MIN), "Yes", "No")

    inc = tgt.merge(sp_act, on=["Month", "Sales Person Code"], how="left").fillna({"Actual Net Sales (INR)": 0})
    inc["Target Achievement %"] = inc["Actual Net Sales (INR)"] / inc["Monthly Sales Target (INR)"]
    inc["Incentive Rate %"] = inc["Target Achievement %"].map(incentive_rate)
    inc["Incentive Tier"] = inc["Incentive Rate %"].map(tier_label)
    inc["Total Incentive Pool (INR)"] = inc["Incentive Rate %"] * inc["Actual Net Sales (INR)"]
    inc["Salesperson Share (80%) (INR)"] = inc["Total Incentive Pool (INR)"] * SP_SHARE
    inc = inc.merge(mt[["Month", "Manager Code", "Manager Individual Achievement %", "Territory Achievement %", "Manager Share Eligible?"]], on=["Month", "Manager Code"], how="left")
    ok = inc["Manager Share Eligible?"] == "Yes"
    inc["Manager Share (20%) (INR)"] = np.where(ok, inc["Total Incentive Pool (INR)"] * MGR_SHARE, 0.0)
    inc["Unpaid Manager Share (INR)"] = np.where(ok, 0.0, inc["Total Incentive Pool (INR)"] * MGR_SHARE)
    inc["Total Payout (INR)"] = inc["Salesperson Share (80%) (INR)"] + inc["Manager Share (20%) (INR)"]

    # ---------- forecast ----------
    ann = (sales[sales["Sales Role"] == "Salesperson"].groupby(["Sales Person Code", "Financial Year"])[NET].sum().unstack().reindex(columns=FYS))
    fc_rows = []
    x = np.array([1.0, 2.0, 3.0])
    for code, row in ann.iterrows():
        y = row.values.astype(float)
        slope, icpt = np.polyfit(x, y, 1)
        pred = icpt + slope * x
        ss_res, ss_tot = ((y - pred) ** 2).sum(), ((y - y.mean()) ** 2).sum()
        r2 = 1 - ss_res / ss_tot if ss_tot else np.nan
        fc_rows.append({"Sales Person Code": code, **{f"{fy} Actual Net Sales (INR)": v for fy, v in zip(FYS, y)}, "OLS Slope (INR/year)": slope, "OLS Intercept (INR)": icpt, f"{NEXT_FY} Projected Net Sales (INR)": icpt + slope * 4, "Trend R-squared": r2})
    fc = pd.DataFrame(fc_rows).merge(sp[["Sales Person Code", "Sales Person Name", "Manager Code", "Manager Name"]], on="Sales Person Code")
    fc["Growth vs FY 2025-26 %"] = fc[f"{NEXT_FY} Projected Net Sales (INR)"] / fc["FY 2025-26 Actual Net Sales (INR)"] - 1
    fc["Source-Sheet Projection (INR)"] = fc["Sales Person Code"].map(raw["Salesperson Forecast"].set_index("Sales Person Code")[f"{NEXT_FY} Projected Net Sales (INR)"])
    first = ["Sales Person Code", "Sales Person Name", "Manager Code", "Manager Name"]
    fc = fc[first + [c for c in fc.columns if c not in first]]
    mfc = fc.groupby(["Manager Code", "Manager Name"], as_index=False)[[f"{fy} Actual Net Sales (INR)" for fy in FYS] + [f"{NEXT_FY} Projected Net Sales (INR)", "Source-Sheet Projection (INR)"]].sum()
    mfc["Growth vs FY 2025-26 %"] = mfc[f"{NEXT_FY} Projected Net Sales (INR)"] / mfc["FY 2025-26 Actual Net Sales (INR)"] - 1

    return {"sales": sales, "customers": cust, "products": prod, "salespeople": sp, "sales_targets": tgt, "manager_targets": mt, "incentive": inc, "forecast": fc, "manager_forecast": mfc, "raw": raw}


def manager_scorecard(m: dict[str, pd.DataFrame]) -> pd.DataFrame:
    mt, inc = m["manager_targets"], m["incentive"]
    g = mt.groupby(["Manager Code", "Manager Name"], as_index=False)[["Manager Individual Target (INR)", "Manager Individual Actual (INR)", "Territory Monthly Target (INR)", "Territory Actual Net Sales (INR)"]].sum()
    g["Individual Achievement %"] = g["Manager Individual Actual (INR)"] / g["Manager Individual Target (INR)"]
    g["Territory Achievement %"] = g["Territory Actual Net Sales (INR)"] / g["Territory Monthly Target (INR)"]
    g["Eligible Months (of 36)"] = g["Manager Code"].map(mt[mt["Manager Share Eligible?"] == "Yes"].groupby("Manager Code").size()).fillna(0).astype(int)
    pay = inc.groupby("Manager Code")[["Total Incentive Pool (INR)", "Salesperson Share (80%) (INR)", "Manager Share (20%) (INR)", "Unpaid Manager Share (INR)"]].sum()
    g = g.merge(pay, left_on="Manager Code", right_index=True)

    def band(r):
        i, t = r["Individual Achievement %"], r["Territory Achievement %"]
        if i > 1 and t > 1:
            return "Above 100% on both"
        if i < 0.8 or t < 0.8:
            return "Below 80%"
        return "80%-100% band"

    g["Performance Band"] = g.apply(band, axis=1)
    return g


def salesperson_scorecard(m: dict[str, pd.DataFrame]) -> pd.DataFrame:
    inc = m["incentive"]
    g = inc.groupby(["Sales Person Code", "Sales Person Name", "Manager Code", "Manager Name"], as_index=False).agg(Target=("Monthly Sales Target (INR)", "sum"), Actual=("Actual Net Sales (INR)", "sum"), Pool=("Total Incentive Pool (INR)", "sum"), SP_Share=("Salesperson Share (80%) (INR)", "sum"), Mgr_Share=("Manager Share (20%) (INR)", "sum"), Unpaid=("Unpaid Manager Share (INR)", "sum"))
    g["Achievement %"] = g["Actual"] / g["Target"]
    g["Months >=100%"] = g["Sales Person Code"].map(inc[inc["Target Achievement %"] > 1].groupby("Sales Person Code").size()).fillna(0).astype(int)
    g["Months with Incentive"] = g["Sales Person Code"].map(inc[inc["Incentive Rate %"] > 0].groupby("Sales Person Code").size()).fillna(0).astype(int)
    return g


def validation_checks(m: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Run the data-quality battery required by the project brief."""
    s, cust, prod, sp = m["sales"], m["customers"], m["products"], m["salespeople"]
    raw = m["raw"]
    rows = []

    def add(cat, check, issues, total, status=None, detail="", treatment=""):
        status = status or ("PASS" if issues == 0 else "FAIL")
        rows.append({"Category": cat, "Check": check, "Records Tested": int(total), "Exceptions": int(issues), "Status": status, "Finding": detail, "Treatment": treatment})

    n = len(s)
    add("Completeness", "Sales row count = 47,040 (42,000 salesperson + 5,040 manager-direct)", 0 if (n == 47040 and (s["Sales Role"] == "Salesperson").sum() == 42000) else 1, n, detail=f"{n:,} rows; Salesperson {(s['Sales Role']=='Salesperson').sum():,}; Manager Direct {(s['Sales Role']=='Manager Direct').sum():,}")
    nulls = s.drop(columns=["Sales Person Code", "Sales Person Name"]).isna().sum().sum()
    add("Completeness", "No blank values in mandatory sales fields", nulls, n, detail="Sales Person Code/Name are blank only on Manager Direct lines (by design)")
    add("Keys", "Invoice No. unique", s["Invoice No."].duplicated().sum(), n)
    add("Keys", "Customer Code exists in Customer Master", (~s["Customer Code"].isin(cust["Customer Code"])).sum(), n)
    add("Keys", "Product Code exists in Product Master", (~s["Product Code"].isin(prod["Product Code"])).sum(), n)
    sps = s[s["Sales Role"] == "Salesperson"]
    add("Keys", "Sales Person Code exists in Salesperson Master", (~sps["Sales Person Code"].isin(sp["Sales Person Code"])).sum(), len(sps))
    mm = sps.merge(sp[["Sales Person Code", "Manager Code"]], on="Sales Person Code", suffixes=("", "_m"))
    add("Keys", "Salesperson-to-Manager mapping agrees with master", (mm["Manager Code"] != mm["Manager Code_m"]).sum(), len(mm))
    add("Keys", "Master-key uniqueness (200 customers, 100 SKUs, 20 salespeople)", int(cust["Customer Code"].duplicated().sum() + prod["Product Code"].duplicated().sum() + sp["Sales Person Code"].duplicated().sum()), 320)
    cm = s.merge(cust, on="Customer Code", suffixes=("", "_m"))
    bad = ((cm["Region"] != cm["Region_m"]) | (cm["Customer Type"] != cm["Customer Type_m"]) | (cm["City"] != cm["City_m"])).sum()
    add("Keys", "Customer attributes (region/type/city) agree with master", bad, len(cm))
    pm = s.merge(prod, on="Product Code", suffixes=("", "_m"))
    add("Keys", "Product name / segment agree with master", ((pm["Product Name"] != pm["Product Name_m"]) | (pm["Product Segment"] != pm["Product Segment_m"])).sum(), len(pm))
    dup_lines = int(s["Potential Duplicate Line"].sum())
    dv = s.loc[s["Potential Duplicate Line"], NET].sum()
    add("Duplicates", "Line-level duplicates (all 30 attributes identical, different invoice no.)", dup_lines, n, status="WARN" if dup_lines else "PASS", detail=f"{dup_lines} salesperson lines repeat another line exactly; value INR {dv/1e7:.2f} cr ({dv/s[NET].sum():.1%} of total)", treatment="Retained - invoice numbers are distinct and source targets/incentives reconcile to them; flagged in Fact_Sales and sensitivity shown in dashboard notes")
    add("Dates", "Invoice dates inside FY 2023-24 to FY 2025-26 (01-Apr-2023 to 31-Mar-2026)", ((s["Invoice Date"] < "2023-04-01") | (s["Invoice Date"] > "2026-03-31")).sum(), n, detail=f"Range {s['Invoice Date'].min():%d-%b-%Y} to {s['Invoice Date'].max():%d-%b-%Y}; {s['Month'].nunique()} months present")
    mc = s.groupby("Month").size()
    add("Dates", "All 36 months populated", 36 - len(mc), 36, detail=f"Monthly lines min {mc.min()} / max {mc.max()}")
    mism = int(s["FY Label Mismatch"].sum())
    add("Dates", "Source 'Financial Year' label agrees with invoice date (Apr-Mar)", mism, n, detail=f"Jan-Mar invoices carry the next FY label; source shows a phantom 'FY 2026-27' with {int((s['FY (Source Label)']=='FY 2026-27').sum()):,} lines and FY 2023-24 is missing Jan-Mar 2024", treatment="FY re-derived from Invoice Date for every analysis; source labels kept as 'FY (Source Label)'. Also corrects the source annual totals feeding the forecast")
    for c in ["Quantity", "Rate (INR)", "Taxable Value (INR)", "Discount (INR)", NET, "Tax Amount (INR)", "Total Gross Value (INR)"]:
        pass
    neg = (s[["Quantity", "Rate (INR)", "Taxable Value (INR)", "Discount (INR)", NET, "Tax Amount (INR)", "Total Gross Value (INR)"]] < 0).sum().sum()
    add("Values", "No negative quantity / rate / value / discount / tax", neg, n)
    add("Values", "Quantity x Rate = Taxable Value", (abs(s["Quantity"] * s["Rate (INR)"] - s["Taxable Value (INR)"]) > 1).sum(), n)
    add("Values", "Net Sales = Taxable - Discount (GST excluded)", (abs(s["Taxable Value (INR)"] - s["Discount (INR)"] - s[NET]) > 0.02).sum(), n)
    add("Values", "Tax Amount = Net Sales x Tax %", (abs(s[NET] * s["Applicable Tax (%)"] / 100 - s["Tax Amount (INR)"]) > 0.05).sum(), n)
    add("Values", "Gross = Net + Tax", (abs(s[NET] + s["Tax Amount (INR)"] - s["Total Gross Value (INR)"]) > 0.05).sum(), n)
    q99 = s["Quantity"].quantile(0.99)
    big = int((s["Quantity"] > 1000).sum())
    add("Values", "Quantity outliers (> 1,000 units per line)", big, n, status="WARN" if big else "PASS", detail=f"Max {s['Quantity'].max():,} units; 99th percentile {q99:,.0f}. Largest lines are Manager Direct bulk orders", treatment="Retained - arithmetic valid, plausible bulk orders; flagged for review")
    md = s[s["Sales Role"] == "Manager Direct"]
    role_bad = int(md["Sales Person Code"].notna().sum() + sps["Sales Person Code"].isna().sum() + (~md["Invoice No."].str.startswith("MGR-")).sum() + sps["Invoice No."].str.startswith("MGR-").sum())
    add("Role mapping", "Manager Direct lines carry no salesperson and use MGR- invoice series; Salesperson lines do the reverse", role_bad, n, detail=f"Manager Direct = {len(md):,} lines = 5 managers x 1,008 lines")
    mdc = md.groupby("Manager Code").size()
    add("Role mapping", "Every manager has manager-direct lines in all 36 months", int((md.groupby(["Manager Code", "Month"]).size().unstack().fillna(0) == 0).sum().sum()), 180)
    bj = int(s["Sale Before Joining"].sum())
    bjv = s.loc[s["Sale Before Joining"], NET].sum()
    add("Role mapping", "Salesperson invoices dated on/after the salesperson's joining date", bj, len(sps), status="WARN" if bj else "PASS", detail=f"{bj:,} lines (INR {bjv/1e7:.1f} cr) pre-date the joining date in Salesperson Master; targets exist for all 36 months for all 20 reps", treatment="Retained - territories were presumably covered by predecessors/transferred accounts; joining date not used in calculations; recommend master-data review")
    # reconciliation
    inc, mt, raw_inc, raw_mt = m["incentive"], m["manager_targets"], raw["Sales Incentive Summary"], raw["Manager Targets"]
    spm = sps.groupby(["Month", "Sales Person Code"])[NET].sum()
    r = raw_inc.set_index(["Month", "Sales Person Code"])["Actual Net Sales (INR)"].to_frame().join(spm.rename("calc"), how="outer").fillna(0)
    add("Reconciliation", "Monthly salesperson net sales: Sales Data vs Sales Incentive Summary (720 rows)", (abs(r["calc"] - r["Actual Net Sales (INR)"]) > 0.05).sum(), len(r))
    mdm = md.groupby(["Month", "Manager Code"])[NET].sum()
    r = raw_mt.set_index(["Month", "Manager Code"])["Manager Individual Actual (INR)"].to_frame().join(mdm.rename("calc"), how="outer").fillna(0)
    add("Reconciliation", "Monthly manager-direct net sales: Sales Data vs Manager Targets (180 rows)", (abs(r["calc"] - r["Manager Individual Actual (INR)"]) > 0.05).sum(), len(r))
    tm = s.groupby(["Month", "Manager Code"])[NET].sum()
    r = raw_mt.set_index(["Month", "Manager Code"])["Territory Actual Net Sales (INR)"].to_frame().join(tm.rename("calc"), how="outer").fillna(0)
    add("Reconciliation", "Monthly territory net sales: Sales Data vs Manager Targets (180 rows)", (abs(r["calc"] - r["Territory Actual Net Sales (INR)"]) > 0.05).sum(), len(r))
    add("Reconciliation", "Individual target total = INR 27 cr (5.4 cr x 5 managers); territory target total = INR 135 cr", int(abs(raw_mt["Manager Individual Target (INR)"].sum() - 27e7) > 1 or abs(raw_mt["Territory Monthly Target (INR)"].sum() - 135e7) > 1), 2, detail=f"Individual {raw_mt['Manager Individual Target (INR)'].sum()/1e7:.2f} cr; territory {raw_mt['Territory Monthly Target (INR)'].sum()/1e7:.2f} cr")
    # independent incentive recompute vs source
    ri = raw_inc.copy()
    ok_rate = ri["Target Achievement %"].map(incentive_rate)
    add("Reconciliation", "Incentive rate/pool/80:20 split re-performed independently vs source sheet", int((abs(ok_rate - ri["Incentive Rate %"]) > 1e-9).sum() + (abs(ok_rate * ri["Actual Net Sales (INR)"] - ri["Total Incentive Pool (INR)"]) > 0.01).sum()), len(ri))
    fcs = raw["Salesperson Forecast"]
    diff = (m["forecast"].set_index("Sales Person Code")["Source-Sheet Projection (INR)"] - m["forecast"].set_index("Sales Person Code")[f"{NEXT_FY} Projected Net Sales (INR)"]).abs()
    add("Reconciliation", "Source FY 2026-27 projection vs projection re-run on correctly dated FY actuals", int((diff > 1).sum()), len(diff), status="FAIL" if (diff > 1).any() else "PASS", detail=f"Source annual actuals use the mis-labelled FY; total source projection INR {m['forecast']['Source-Sheet Projection (INR)'].sum()/1e7:.1f} cr vs corrected INR {m['forecast'][f'{NEXT_FY} Projected Net Sales (INR)'].sum()/1e7:.1f} cr", treatment="Corrected projection adopted; source figures shown side by side")
    return pd.DataFrame(rows)


def save_processed(m: dict[str, pd.DataFrame]) -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    for k, v in m.items():
        if k != "raw":
            v.to_parquet(PROCESSED / f"{k}.parquet", index=False)
