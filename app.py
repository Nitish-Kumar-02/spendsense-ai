import os
import json
import io
from datetime import timedelta
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="SpendSense AI", page_icon="💰", layout="wide")

DATA = "data/transactions.csv"
INCOME_FILE = "data/income.json"
MODELS = {"category": "models/category_model.pkl", "anomaly": "models/anomaly_model.pkl", "forecast": "models/forecast_model.pkl", "health": "models/health_model.pkl", "category_map": "models/category_map.pkl"}
COLS = ["date", "merchant", "description", "category", "amount", "type"]
CAT_OPTIONS = ["Food Delivery", "Groceries", "Transport", "Shopping", "Entertainment", "Bills", "Health", "Subscriptions", "Rent", "Salary", "Other Income", "Unknown", "Other"]
NAV_DASH = "🏠 Dashboard"
NAV_MANAGE = "💰 Manage Your Money"
NAV_DATA = "✏️ My Data (Edit All)"

def apply_style(animate=False):
    anim_css = ""
    if animate:
        anim_css = """
        @keyframes resultIn {
          0% {opacity: 0; transform: translateY(-20px) scale(0.985);}
          100% {opacity: 1; transform: translateY(0px) scale(1);}
        }
        [data-testid="stVerticalBlockBorderWrapper"] {
          animation: resultIn 0.5s cubic-bezier(0.22, 1, 0.36, 1) both;
        }
        """
    css = """
    <style>
    html {scroll-behavior: smooth;}
    .block-container {max-width:1150px; padding-top:28px; padding-bottom:42px;}
    .stApp {background-color:#f8fafc;}
    [data-testid="stHorizontalBlock"] {align-items:stretch !important;}
    [data-testid="column"] > div {height:100%;}
    [data-testid="stVerticalBlockBorderWrapper"] {
      border-radius:18px !important;
      border:1px solid #e5e7eb !important;
      background:#ffffff;
      box-shadow:0 6px 24px rgba(15,23,42,0.05);
      height:100%;
      transition: transform 0.25s ease, box-shadow 0.25s ease;
    }
    [data-testid="stVerticalBlockBorderWrapper"]:hover {
      transform: translateY(-3px);
      box-shadow:0 12px 32px rgba(15,23,42,0.09);
    }
    .stButton > button {border-radius:12px !important; min-height:44px; font-weight:600 !important; transition: all 0.2s ease;}
    section[data-testid="stSidebar"] {background-color:#ffffff;}
    """ + anim_css + """
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)

apply_style(st.session_state.get("animate_once", False))

def format_inr(a):
    return f"₹{float(a):,.0f}"

def monthly_summary(df):
    if df.empty:
        return pd.DataFrame(columns=["month", "income", "expense", "savings", "savings_rate"])
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"])
    d["month"] = d["date"].dt.to_period("M").astype(str)
    inc = d[d["type"] == "Income"].groupby("month")["amount"].sum()
    exp = d[d["type"] == "Expense"].groupby("month")["amount"].sum()
    s = pd.DataFrame({"income": inc, "expense": exp}).fillna(0)
    s["savings"] = s["income"] - s["expense"]
    s["savings_rate"] = np.where(s["income"] > 0, s["savings"] / s["income"] * 100, 0)
    return s.reset_index()

def daily_series(df):
    if df.empty:
        return pd.Series(dtype=float)
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"])
    e = d[d["type"] == "Expense"]
    if e.empty:
        return pd.Series(dtype=float)
    daily = e.groupby("date")["amount"].sum()
    idx = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    return daily.reindex(idx, fill_value=0)

def forecast_features(history, td):
    return np.array([[history[-1], history[-7], float(np.mean(history[-7:])), td.weekday(), td.day]], dtype=float)

def clean_csv(raw):
    df = raw.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    df = df.rename(columns={"particulars": "description", "narration": "description", "txn_date": "date", "value_date": "date", "merchant_name": "merchant", "payee": "merchant", "debit": "amount_debit", "withdrawal": "amount_debit", "credit": "amount_credit", "deposit": "amount_credit"})
    if "amount" not in df.columns and ("amount_debit" in df.columns or "amount_credit" in df.columns):
        df["amount"] = np.nan
        if "amount_debit" in df.columns:
            df["amount"] = pd.to_numeric(df["amount_debit"], errors="coerce")
        if "amount_credit" in df.columns:
            credit = pd.to_numeric(df["amount_credit"], errors="coerce")
            df["amount"] = df["amount"].fillna(credit) if "amount_debit" in df.columns else credit
    if "date" not in df.columns or "amount" not in df.columns:
        raise ValueError("CSV must have date and amount columns")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce").abs()
    df = df.dropna(subset=["date", "amount"])
    if "description" not in df.columns:
        df["description"] = df.get("merchant", "Transaction")
    if "merchant" not in df.columns:
        df["merchant"] = df["description"]
    if "category" not in df.columns:
        df["category"] = "Unknown"
    if "type" not in df.columns:
        if "amount_credit" in df.columns:
            df["type"] = np.where(pd.to_numeric(df["amount_credit"], errors="coerce").fillna(0) > 0, "Income", "Expense")
        else:
            df["type"] = "Expense"
    df["merchant"] = df["merchant"].fillna(df["description"]).astype(str)
    df["description"] = df["description"].fillna(df["merchant"]).astype(str)
    df["category"] = df["category"].fillna("Unknown").astype(str)
    df["type"] = df["type"].fillna("Expense").astype(str)
    return df[COLS].sort_values("date").reset_index(drop=True)

@st.cache_resource
def load_models():
    m = {}
    for k, p in MODELS.items():
        if os.path.exists(p):
            try:
                m[k] = joblib.load(p)
            except Exception:
                pass
    return m

@st.cache_data
def load_data():
    if not os.path.exists(DATA):
        return pd.DataFrame(columns=COLS)
    df = pd.read_csv(DATA, parse_dates=["date"])
    for c in COLS:
        if c not in df.columns:
            df[c] = 0 if c == "amount" else ""
    df = df[COLS].copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    df = df.dropna(subset=["date", "amount"]).sort_values("date").reset_index(drop=True)
    for c in ["merchant", "description", "category", "type"]:
        df[c] = df[c].fillna("Transaction").astype(str)
    return df

def save_data(df):
    os.makedirs("data", exist_ok=True)
    out = df.copy()
    for c in COLS:
        if c not in out.columns:
            out[c] = 0 if c == "amount" else ""
    out = out[COLS].copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out["amount"] = pd.to_numeric(out["amount"], errors="coerce")
    out = out.dropna(subset=["date", "amount"]).sort_values("date").reset_index(drop=True)
    for c in ["merchant", "description", "category", "type"]:
        out[c] = out[c].fillna("Transaction").astype(str)
    out.loc[out["merchant"].str.strip() == "", "merchant"] = out.loc[out["merchant"].str.strip() == "", "description"]
    out.loc[out["category"].str.strip() == "", "category"] = "Unknown"
    out.to_csv(DATA, index=False)
    load_data.clear()
    return out

def load_monthly_income(df):
    if os.path.exists(INCOME_FILE):
        try:
            with open(INCOME_FILE, "r", encoding="utf-8") as f:
                return float(json.load(f).get("monthly_income", 60000))
        except Exception:
            pass
    if not df.empty and "Salary" in df["category"].values:
        return float(df[df["category"] == "Salary"]["amount"].iloc[-1])
    return 60000.0

def queue_sidebar_income(amount):
    st.session_state["pending_sidebar_income"] = float(amount)

def save_and_refresh(updated, message):
    saved = save_data(updated)
    sal = saved[saved["category"] == "Salary"]
    if not sal.empty:
        try:
            with open(INCOME_FILE, "w", encoding="utf-8") as f:
                json.dump({"monthly_income": float(sal["amount"].iloc[-1])}, f)
            queue_sidebar_income(float(sal["amount"].iloc[-1]))
        except Exception:
            pass
    st.session_state["msg"] = message
    st.rerun()

def update_income(amount):
    amount = float(amount)
    if amount <= 0:
        st.warning("Please enter income greater than 0")
        return
    os.makedirs("data", exist_ok=True)
    with open(INCOME_FILE, "w", encoding="utf-8") as f:
        json.dump({"monthly_income": amount}, f)
    df2 = load_data().copy()
    row = {"date": pd.Timestamp.today(), "merchant": "Employer", "description": "Monthly salary credited", "category": "Salary", "amount": amount, "type": "Income"}
    if df2.empty:
        df2 = pd.DataFrame([row])
    elif (df2["category"] == "Salary").any():
        df2.loc[df2["category"] == "Salary", "amount"] = amount
    else:
        df2 = pd.concat([df2, pd.DataFrame([row])], ignore_index=True)
    save_data(df2)
    queue_sidebar_income(amount)
    st.session_state["msg"] = f"Income updated to {format_inr(amount)} successfully!"
    st.rerun()

def get_config(extra_categories=None):
    cats = set(CAT_OPTIONS)
    if "df" in globals() and not df.empty:
        cats.update(df["category"].astype(str).unique().tolist())
    if extra_categories is not None:
        cats.update([str(c) for c in extra_categories])
    return {
        "date": st.column_config.DateColumn(label="Date", format="YYYY-MM-DD"),
        "amount": st.column_config.NumberColumn(label="Amount (INR)", format="%.2f"),
        "category": st.column_config.SelectboxColumn(label="Category", options=sorted(cats)),
        "type": st.column_config.SelectboxColumn(label="Type", options=["Expense", "Income"]),
    }

def advisor_answer(qtext, income, food, subs, daily_avg, top_cat, top_amt, sr):
    q = qtext.lower()
    if "food" in q:
        return f"You spent {format_inr(food)} on food delivery in the last 30 days. Cutting 20% can save about {format_inr(food * 0.2)} per month."
    if "subscription" in q:
        return f"Your subscriptions cost about {format_inr(subs)} per month. Your income is {format_inr(income)}. Cancelling unused subscriptions is the fastest saving."
    if "save" in q or "saving" in q or "goal" in q or "income" in q:
        return f"Your income is {format_inr(income)}/month. Save 20% = {format_inr(income * 0.2)} per month. Automate saving on salary day."
    if "forecast" in q or "next month" in q or "future" in q:
        return f"Your average daily spending is {format_inr(daily_avg)}. Next 30 days may cost around {format_inr(daily_avg * 30)}."
    if "health" in q or "score" in q:
        return f"Your latest savings rate is {sr:.1f}%. Open Financial Health in Manage Your Money for the full score."
    if "spend" in q or "where" in q or "category" in q:
        return f"Your biggest spending in the last 30 days is {top_cat} at {format_inr(top_amt)}."
    return f"Income {format_inr(income)}/month. Biggest category is {top_cat} ({format_inr(top_amt)}). Food: {format_inr(food)} in 30 days. Subscriptions: {format_inr(subs)}/month. Cut the top category by 10% and save that money."

def section_label(text):
    st.markdown(f'<div style="font-size:12px; letter-spacing:2px; font-weight:700; color:#94a3b8; text-transform:uppercase; margin:24px 0 12px 0;">{text}</div>', unsafe_allow_html=True)

def tool_card(col, icon, title, desc, tool_id, button_label, always_open=False):
    is_active = st.session_state.get("manage_tool") == tool_id
    badge = "✓ Opened below" if is_active else ""
    label = button_label
    if is_active and not always_open:
        label = "Close ▲"
    with col:
        with st.container(border=True):
            st.markdown(f"""
            <div style="text-align:center; padding-top:8px;">
              <div style="font-size:42px; line-height:1;">{icon}</div>
              <div style="font-size:17px; font-weight:700; color:#0f172a; margin-top:12px; min-height:44px;">{title}</div>
              <div style="font-size:13px; color:#64748b; line-height:1.5; min-height:42px;">{desc}</div>
              <div style="font-size:12px; font-weight:700; color:#059669; min-height:22px;">{badge}</div>
            </div>
            """, unsafe_allow_html=True)
            if st.button(label, key=f"open_{tool_id}", use_container_width=True, type="primary" if is_active else "secondary"):
                if always_open:
                    st.session_state["manage_tool"] = tool_id
                elif is_active:
                    st.session_state["manage_tool"] = None
                else:
                    st.session_state["manage_tool"] = tool_id
                st.session_state["pending_nav"] = NAV_MANAGE
                st.session_state["animate_once"] = True
                st.rerun()

models = load_models()
df = load_data()
if st.session_state.get("msg"):
    st.success(st.session_state.pop("msg"))

current_income = load_monthly_income(df)
income_total = float(df.loc[df["type"] == "Income", "amount"].sum()) if not df.empty else 0.0
expense_total = float(df.loc[df["type"] == "Expense", "amount"].sum()) if not df.empty else 0.0

if "nav_page" not in st.session_state:
    st.session_state["nav_page"] = NAV_DASH
if "pending_nav" in st.session_state:
    st.session_state["nav_page"] = st.session_state.pop("pending_nav")
if "manage_tool" not in st.session_state:
    st.session_state["manage_tool"] = None
if "animate_once" not in st.session_state:
    st.session_state["animate_once"] = False
if "sidebar_income" not in st.session_state:
    st.session_state["sidebar_income"] = float(current_income)
if "pending_sidebar_income" in st.session_state:
    st.session_state["sidebar_income"] = float(st.session_state.pop("pending_sidebar_income"))

st.sidebar.title("💰 SpendSense AI")
st.sidebar.subheader("Your Income")
sidebar_income = st.sidebar.number_input("Monthly Income (INR)", min_value=0.0, step=1000.0, key="sidebar_income", help="Type your salary, then click Update Income")
if st.sidebar.button("Update Income", use_container_width=True):
    update_income(sidebar_income)
st.sidebar.divider()
page = st.sidebar.radio("Menu", [NAV_DASH, NAV_MANAGE, NAV_DATA], key="nav_page")
st.sidebar.divider()
st.sidebar.metric("Total Savings", format_inr(income_total - expense_total))
st.sidebar.caption("Simple money tracker. Not financial advice.")
if len(models) < len(MODELS):
    st.sidebar.warning("Some AI files are missing. App still works. Run py train_models.py in another terminal for full AI.")

def render_leak():
    if df.empty:
        st.info("No data yet. Go to My Data page to add data.")
        return
    expenses = df[df["type"] == "Expense"].copy()
    months = max(df["date"].dt.to_period("M").nunique(), 1)
    subs = expenses[expenses["category"] == "Subscriptions"]
    monthly_subs = float(subs["amount"].sum() / months) if not subs.empty else 0.0
    c1, c2 = st.columns(2)
    c1.metric("Wasted on Subscriptions / Month", format_inr(monthly_subs))
    c2.metric("Months Checked", months)
    monthly = monthly_summary(df)
    if not monthly.empty:
        fig_line = px.line(monthly, x="month", y=["income", "expense"], markers=True, title="Income vs Expenses Every Month", template="plotly_white")
        st.plotly_chart(fig_line, use_container_width=True)
    if not expenses.empty:
        left, right = st.columns(2, gap="medium")
        with left:
            fig_pie = px.pie(expenses, values="amount", names="category", hole=0.45, title="Spending by Category", template="plotly_white")
            st.plotly_chart(fig_pie, use_container_width=True)
        with right:
            avg = (expenses.groupby("category")["amount"].sum() / months).sort_values(ascending=True)
            avg_df = avg.reset_index()
            avg_df.columns = ["Category", "Average Monthly (INR)"]
            fig_bar = px.bar(avg_df, x="Average Monthly (INR)", y="Category", orientation="h", title="Average Monthly Spending by Category", template="plotly_white")
            st.plotly_chart(fig_bar, use_container_width=True)
    st.subheader("Where money goes every month")
    avg2 = (expenses.groupby("category")["amount"].sum() / months).sort_values(ascending=False)
    st.dataframe(avg2.rename("Average Monthly (INR)").reset_index(), use_container_width=True)
    st.subheader("Your subscriptions")
    if subs.empty:
        st.info("No subscriptions found.")
    else:
        summary = subs.groupby("merchant")["amount"].agg(["sum", "count"]).reset_index().sort_values("sum", ascending=False)
        summary.columns = ["Subscription", "Total Paid (INR)", "Times Paid"]
        st.dataframe(summary, use_container_width=True)
    st.subheader("Unusual / big transactions")
    if "anomaly" in models and "category_map" in models and not expenses.empty:
        a = expenses.copy()
        a["hour"] = a["date"].dt.hour
        a["weekday"] = a["date"].dt.weekday
        a["category_code"] = a["category"].map(models["category_map"]).fillna(-1).astype(int)
        preds = models["anomaly"].predict(a[["amount", "hour", "weekday", "category_code"]].values)
        found = a[preds == -1].sort_values("amount", ascending=False)
        if found.empty:
            st.success("No unusual transactions found.")
        else:
            st.warning(f"Found {len(found)} unusual transactions")
            show = found[["date", "merchant", "category", "amount"]].copy()
            show["date"] = pd.to_datetime(show["date"]).dt.date
            st.dataframe(show, use_container_width=True)
    else:
        st.info("Unusual detection needs AI models. Run py train_models.py.")
    st.caption("To change any amount, go to My Data (Edit All) in the sidebar.")

def render_health():
    monthly = monthly_summary(df)
    if not monthly.empty and float(monthly.iloc[-1]["income"]) > 0:
        latest = monthly.iloc[-1]
        def_sr = float(np.clip(latest["savings_rate"], 0, 60))
        def_er = float(np.clip(latest["expense"] / latest["income"] * 100, 0, 120))
    else:
        def_sr, def_er = 22.0, 68.0
    st.write("Move the sliders to match your life, then calculate.")
    c1, c2 = st.columns(2)
    with c1:
        sr = st.slider("Savings Rate (%)", 0, 60, int(def_sr))
        er = st.slider("Expense Ratio (%)", 0, 120, int(def_er))
        cu = st.slider("Credit Card Use (%)", 0, 100, 35)
    with c2:
        ot = st.slider("On-time Payments (%)", 0, 100, 90)
        inv = st.slider("Investment Ratio (%)", 0, 50, 15)
        em = st.slider("Emergency Fund (months)", 0.0, 12.0, 3.0, step=0.5)
    if st.button("Calculate My Score", type="primary"):
        score = float(np.clip(sr * 1.2 + (100 - er) * 0.35 + (100 - cu) * 0.25 + ot * 0.25 + inv * 0.4 + em * 2, 0, 100))
        if "health" in models:
            label = str(models["health"].predict(np.array([[sr, er, cu, ot, inv, em]], dtype=float))[0])
        else:
            label = "Excellent" if score >= 70 else "Good" if score >= 50 else "At Risk" if score >= 35 else "Critical"
        left, right = st.columns(2)
        with left:
            fig = go.Figure(go.Indicator(mode="gauge+number", value=score, title={"text": "Health Score"}, gauge={"axis": {"range": [0, 100]}}))
            st.plotly_chart(fig, use_container_width=True)
        with right:
            st.metric("Your Result", label)
            if cu > 50:
                st.write("- Reduce credit card use below 30%")
            if sr < 20:
                st.write("- Increase savings to at least 20% of income")
            if em < 3:
                st.write("- Build a 3-month emergency fund")
            if inv < 10:
                st.write("- Start a small monthly investment")
            if sr >= 20 and cu <= 30:
                st.write("- Strong habits. Keep it up!")
    st.caption("Demo score only. Not financial advice.")

def render_advisor():
    if df.empty:
        st.info("No data yet. Go to My Data page to add data.")
        return
    expenses = df[df["type"] == "Expense"].copy()
    last30 = expenses[expenses["date"] >= df["date"].max() - timedelta(days=30)]
    months = max(df["date"].dt.to_period("M").nunique(), 1)
    if not last30.empty:
        grouped = last30.groupby("category")["amount"].sum().sort_values(ascending=False)
        def_top_cat = str(grouped.index[0])
        def_top_amt = float(grouped.iloc[0])
    else:
        def_top_cat, def_top_amt = "Unknown", 0.0
    def_food = float(last30.loc[last30["category"] == "Food Delivery", "amount"].sum()) if not last30.empty else 0.0
    def_subs = float(expenses.loc[expenses["category"] == "Subscriptions", "amount"].sum() / months)
    series = daily_series(df)
    def_daily = float(series.tail(30).mean()) if len(series) else 0.0
    monthly = monthly_summary(df)
    def_sr = float(monthly.iloc[-1]["savings_rate"]) if not monthly.empty else 0.0
    with st.expander("Advisor numbers (optional - already filled from your data)", expanded=False):
        c1, c2, c3 = st.columns(3)
        with c1:
            adv_income = st.number_input("Monthly Income (INR)", min_value=0.0, step=1000.0, value=float(current_income))
            adv_food = st.number_input("Food Last 30 Days (INR)", min_value=0.0, step=100.0, value=float(def_food))
        with c2:
            adv_subs = st.number_input("Subscriptions / Month (INR)", min_value=0.0, step=100.0, value=float(def_subs))
            adv_daily = st.number_input("Average Daily Spending (INR)", min_value=0.0, step=100.0, value=float(def_daily))
        with c3:
            adv_top_amt = st.number_input("Top Category Amount (INR)", min_value=0.0, step=100.0, value=float(def_top_amt))
            adv_sr = st.number_input("Savings Rate (%)", min_value=0.0, max_value=100.0, step=0.5, value=float(def_sr))
        adv_top_cat = st.text_input("Top Category Name", value=def_top_cat)
    st.write("Tap a quick question or type your own:")
    preset = None
    b1, b2, b3, b4 = st.columns(4)
    if b1.button("Where is money spent?", use_container_width=True):
        preset = "Where is my money spent?"
    if b2.button("Food expenses", use_container_width=True):
        preset = "How much is food expenses?"
    if b3.button("Subscriptions", use_container_width=True):
        preset = "What are my subscriptions?"
    if b4.button("How to save?", use_container_width=True):
        preset = "How can I save money?"
    question = st.text_input("Type your question", placeholder="Example: How can I save money?")
    ask = st.button("Ask Advisor", type="primary")
    final_question = None
    if preset:
        final_question = preset
    elif ask and question.strip():
        final_question = question
    if final_question:
        answer = advisor_answer(final_question, adv_income, adv_food, adv_subs, adv_daily, adv_top_cat, adv_top_amt, adv_sr)
        with st.chat_message("assistant"):
            st.write(answer)

def render_savings():
    if df.empty:
        cat_monthly = pd.Series(dtype=float)
    else:
        expenses = df[df["type"] == "Expense"]
        months = max(df["date"].dt.to_period("M").nunique(), 1)
        cat_monthly = expenses.groupby("category")["amount"].sum() / months
    def avg_for(cat):
        return float(cat_monthly.get(cat, 0))
    st.write("Move sliders to see how small cuts grow into big savings.")
    food_cut = st.slider("Cut Food Delivery by (%)", 0, 80, 30)
    shop_cut = st.slider("Cut Shopping by (%)", 0, 80, 25)
    ent_cut = st.slider("Cut Entertainment by (%)", 0, 80, 25)
    c1, c2, c3 = st.columns(3)
    with c1:
        return_pct = st.number_input("Return (% / year)", min_value=0.0, max_value=30.0, value=7.0, step=0.5)
    with c2:
        years_val = int(st.number_input("Years", min_value=1, max_value=40, value=10, step=1))
    with c3:
        initial_amount = st.number_input("Starting Amount (INR)", min_value=0.0, step=1000.0, value=0.0)
    monthly_save = avg_for("Food Delivery") * food_cut / 100 + avg_for("Shopping") * shop_cut / 100 + avg_for("Entertainment") * ent_cut / 100
    balance = float(initial_amount)
    yearly = [balance]
    rate = (float(return_pct) / 100.0) / 12.0
    for month in range(1, years_val * 12 + 1):
        balance = balance * (1 + rate) + monthly_save
        if month % 12 == 0:
            yearly.append(balance)
    m1, m2, m3 = st.columns(3)
    m1.metric("Monthly Saving", format_inr(monthly_save))
    m2.metric("Yearly Saving", format_inr(monthly_save * 12))
    m3.metric(f"In {years_val} Years", format_inr(balance))
    st.markdown(r"$$FV = P \left[\frac{(1+r)^n - 1}{r}\right]$$")
    fig = px.line(x=list(range(years_val + 1)), y=yearly, markers=True, title="Growth of Monthly Savings", template="plotly_white")
    fig.update_layout(xaxis_title="Year", yaxis_title="Value (INR)")
    st.plotly_chart(fig, use_container_width=True)

def render_forecast():
    daily = daily_series(df)
    if len(daily) < 14:
        st.warning("Need at least 14 days of expense data. Add data in My Data page.")
        return
    salary_rows = df[df["category"] == "Salary"]
    default_salary = float(salary_rows["amount"].iloc[-1]) if not salary_rows.empty else float(current_income)
    rent_rows = df[df["category"] == "Rent"]
    default_rent = float(rent_rows["amount"].iloc[-1]) if not rent_rows.empty else 0.0
    c1, c2, c3 = st.columns(3)
    with c1:
        salary_input = st.number_input("Monthly Salary (INR)", min_value=0.0, step=1000.0, value=float(default_salary))
    with c2:
        rent_input = st.number_input("Monthly Rent (INR)", min_value=0.0, step=1000.0, value=float(default_rent))
    with c3:
        forecast_days = int(st.number_input("Forecast Days", min_value=7, max_value=90, value=30, step=1))
    history = list(daily.values.astype(float))
    last_date = daily.index.max()
    dates = []
    preds = []
    for day in range(1, forecast_days + 1):
        td = last_date + timedelta(days=day)
        if "forecast" in models:
            p = max(float(models["forecast"].predict(forecast_features(history, td))[0]), 0.0)
        else:
            p = float(np.mean(history[-7:]))
        dates.append(td)
        preds.append(p)
        history.append(p)
    fig = go.Figure()
    h = daily.tail(60)
    fig.add_trace(go.Scatter(x=h.index, y=h.values, mode="lines", name="Past Spending"))
    fig.add_trace(go.Scatter(x=dates, y=preds, mode="lines+markers", name="Future Forecast", line=dict(color="red", dash="dash")))
    fig.update_layout(title="Your Spending - Past and Future", template="plotly_white")
    st.plotly_chart(fig, use_container_width=True)
    total = float(np.sum(preds))
    m1, m2, m3 = st.columns(3)
    m1.metric(f"Next {forecast_days} Days", format_inr(total))
    m2.metric("Daily Average", format_inr(total / forecast_days if forecast_days else 0))
    m3.metric("Left After Salary + Rent", format_inr(salary_input - rent_input - total))

def render_add():
    st.write("Add one expense or income. Category is suggested by AI - you can change it.")
    merchant = st.text_input("Merchant name", "Zomato")
    desc = st.text_input("Description", "UPI payment to Zomato")
    amount = st.number_input("Amount (INR)", min_value=1.0, step=10.0)
    ttype = st.selectbox("Type", ["Expense", "Income"])
    tdate = st.date_input("Date", value=pd.Timestamp.now().date())
    if ttype == "Expense" and "category" in models:
        try:
            predicted = str(models["category"].predict([f"{merchant} {desc}".lower()])[0])
        except Exception:
            predicted = "Other"
    elif ttype == "Income":
        predicted = "Salary" if "salary" in desc.lower() else "Other Income"
    else:
        predicted = "Other"
    options = list(CAT_OPTIONS)
    if predicted not in options:
        options = [predicted] + options
    selected = st.selectbox("Category (AI suggested - change if you want)", options, index=options.index(predicted))
    if st.button("Save Transaction", type="primary"):
        if not merchant.strip():
            st.warning("Please enter merchant name")
        else:
            row = pd.DataFrame([{"date": pd.to_datetime(tdate), "merchant": merchant, "description": desc, "category": selected, "amount": float(amount), "type": ttype}])
            save_and_refresh(pd.concat([df, row], ignore_index=True), f"Saved! Category: {selected}")

def render_upload():
    st.write("Upload your bank CSV. Preview will open, then click Save.")
    st.caption("Best columns: date, merchant, description, category, amount, type")
    template = pd.DataFrame([{"date": "2026-01-05", "merchant": "Zomato", "description": "UPI payment to Zomato", "category": "Unknown", "amount": 650, "type": "Expense"}, {"date": "2026-01-06", "merchant": "Uber", "description": "Cab ride", "category": "Unknown", "amount": 420, "type": "Expense"}])
    st.download_button("Download Sample CSV", data=template.to_csv(index=False).encode("utf-8"), file_name="template.csv", mime="text/csv")
    up = st.file_uploader("Choose CSV file", type=["csv"])
    if up is not None:
        raw = up.getvalue()
        try:
            cleaned = clean_csv(pd.read_csv(io.BytesIO(raw)))
        except Exception as e:
            st.error(str(e))
            cleaned = None
        if cleaned is not None:
            if cleaned.empty:
                st.warning("No valid rows found in this file.")
            else:
                st.success(f"Found {len(cleaned)} rows. You can edit cells below, then save.")
                edited = st.data_editor(cleaned, use_container_width=True, num_rows="dynamic", column_config=get_config(cleaned["category"].unique().tolist()))
                upload_id = f"{up.name}-{len(raw)}"
                if st.session_state.get("saved_upload") == upload_id:
                    st.success("This file is already saved. Upload a new file to add more.")
                elif st.button("Save Uploaded Data", type="primary"):
                    rows = edited.copy()
                    rows["date"] = pd.to_datetime(rows["date"], errors="coerce")
                    rows["amount"] = pd.to_numeric(rows["amount"], errors="coerce")
                    rows = rows.dropna(subset=["date", "amount"])
                    for c in COLS:
                        if c not in rows.columns:
                            rows[c] = "Unknown" if c == "category" else "Transaction"
                    for c in ["merchant", "description", "category", "type"]:
                        rows[c] = rows[c].fillna("Unknown").astype(str)
                    if "category" in models:
                        mask = rows["category"].astype(str).str.strip().str.lower().isin(["", "unknown", "other"])
                        if mask.any():
                            texts = (rows.loc[mask, "merchant"].astype(str) + " " + rows.loc[mask, "description"].astype(str)).str.lower()
                            rows.loc[mask, "category"] = models["category"].predict(texts).astype(str)
                    st.session_state["saved_upload"] = upload_id
                    save_and_refresh(pd.concat([df, rows[COLS]], ignore_index=True), "CSV data saved successfully!")

def render_mydata():
    st.markdown('<div style="text-align:center; font-size:28px; font-weight:800; color:#0f172a;">✏️ My Data (Edit All)</div>', unsafe_allow_html=True)
    st.markdown('<div style="text-align:center; color:#64748b; margin:6px 0 18px 0;">Click any cell and type. Add or delete rows, then click Save.</div>', unsafe_allow_html=True)
    with st.container(border=True):
        st.subheader("Your Monthly Income")
        st.write(f"Current income: **{format_inr(current_income)}**")
        with st.form("mydata_income_form"):
            new_income = st.number_input("Monthly Income (INR)", min_value=0.0, step=1000.0, value=float(current_income))
            income_clicked = st.form_submit_button("Update Income")
        if income_clicked:
            update_income(new_income)
    st.subheader("All Your Transactions")
    if df.empty:
        st.warning("No data yet. Run py train_models.py once, or add data from Manage Your Money -> Add / Upload.")
        return
    edit_df = df.copy()
    edit_df["date"] = pd.to_datetime(edit_df["date"]).dt.date
    edited = st.data_editor(edit_df, use_container_width=True, num_rows="dynamic", column_config=get_config())
    if st.button("💾 Save All Changes", type="primary"):
        save_and_refresh(edited.copy(), "All data saved successfully!")
    st.download_button("Download My Data as CSV", data=df.to_csv(index=False).encode("utf-8"), file_name="my_transactions.csv", mime="text/csv")

if page == NAV_DASH:
    st.markdown('<div style="text-align:center; font-size:32px; font-weight:800; color:#0f172a;">🏠 Dashboard</div>', unsafe_allow_html=True)
    st.markdown('<div style="text-align:center; color:#64748b; margin:6px 0 18px 0;">Your money at a glance.</div>', unsafe_allow_html=True)
    with st.container(border=True):
        st.subheader("✏️ Monthly Income")
        with st.form("dash_income_form"):
            dash_income = st.number_input("Monthly Income (INR)", min_value=0.0, step=1000.0, value=float(current_income))
            dash_submitted = st.form_submit_button("Update Income and Refresh", use_container_width=True)
        if dash_submitted:
            update_income(dash_income)
    if df.empty:
        st.info("No data yet. Go to My Data page or run py train_models.py.")
    else:
        st.markdown('<div style="height:14px"></div>', unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4, gap="medium")
        c1.metric("Total Income", format_inr(income_total))
        c2.metric("Total Expenses", format_inr(expense_total))
        c3.metric("Total Savings", format_inr(income_total - expense_total))
        c4.metric("Savings Rate", f"{((income_total - expense_total) / income_total * 100 if income_total else 0):.1f}%")
        monthly = monthly_summary(df)
        st.plotly_chart(px.line(monthly, x="month", y=["income", "expense"], markers=True, title="Income vs Expenses Every Month", template="plotly_white"), use_container_width=True)
        expenses = df[df["type"] == "Expense"]
        left, right = st.columns(2, gap="medium")
        with left:
            if not expenses.empty:
                st.plotly_chart(px.pie(expenses, values="amount", names="category", hole=0.4, title="Where Money Goes", template="plotly_white"), use_container_width=True)
        with right:
            if not expenses.empty:
                top = expenses.groupby("merchant")["amount"].sum().reset_index().nlargest(8, "amount").sort_values("amount")
                st.plotly_chart(px.bar(top, x="amount", y="merchant", orientation="h", title="Top Shops / Merchants", template="plotly_white"), use_container_width=True)
        st.subheader("Recent Transactions")
        recent = df.sort_values("date", ascending=False).head(10).copy()
        recent["date"] = pd.to_datetime(recent["date"]).dt.date
        st.dataframe(recent, use_container_width=True)
    section_label("Manage Your Money — Choose a Tool")
    dash_cols = st.columns(4, gap="medium")
    tool_card(dash_cols[0], "🔍", "Leak Detector", "Find wasted subscriptions and unusual spending.", "leak", "Open Leak Detector", always_open=True)
    tool_card(dash_cols[1], "❤️", "Financial Health", "Check your money health score and tips.", "health", "Open Financial Health", always_open=True)
    tool_card(dash_cols[2], "🤖", "AI Advisor", "Ask questions about your money.", "advisor", "Open AI Advisor", always_open=True)
    tool_card(dash_cols[3], "🎯", "Savings Simulator", "See how small cuts grow in the future.", "savings", "Open Savings Simulator", always_open=True)

elif page == NAV_MANAGE:
    st.markdown('<div style="text-align:center; padding-top:6px;">', unsafe_allow_html=True)
    st.markdown('<div style="text-align:center; font-size:34px; font-weight:800; color:#0f172a;">💰 Manage Your Money</div>', unsafe_allow_html=True)
    st.markdown('<div style="text-align:center; color:#64748b; font-size:15px; margin-top:6px;">Pick a tool below. Its result will open in the middle, and Quick Actions will move down.</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    section_label("Your Results")
    cols = st.columns(4, gap="medium")
    tool_card(cols[0], "🔍", "Leak Detector", "Find money leaks and subscriptions.", "leak", "Open Leak Detector")
    tool_card(cols[1], "❤️", "Financial Health", "Get your score and simple tips.", "health", "Open Financial Health")
    tool_card(cols[2], "🤖", "AI Advisor", "Ask anything about your money.", "advisor", "Open AI Advisor")
    tool_card(cols[3], "🎯", "Savings Simulator", "Small cuts, big future money.", "savings", "Open Savings Simulator")

    section_label("Result")

    tool = st.session_state.get("manage_tool", None)
    with st.container(border=True):
        if tool is None:
            st.markdown("""
            <div style="text-align:center; padding:28px 10px;">
              <div style="font-size:36px;">👆</div>
              <div style="font-size:17px; font-weight:700; color:#0f172a; margin-top:10px;">Select a tool above</div>
              <div style="font-size:13px; color:#64748b; margin-top:6px;">Click Open on Leak Detector, Financial Health, AI Advisor or Savings Simulator.<br>Its graphs and result will appear here, and Quick Actions will slide down below.</div>
            </div>
            """, unsafe_allow_html=True)
        elif tool == "leak":
            st.markdown('<div style="text-align:center; font-size:20px; font-weight:700; color:#0f172a; margin-bottom:16px;">🔍 Leak Detector — Results</div>', unsafe_allow_html=True)
            render_leak()
        elif tool == "health":
            st.markdown('<div style="text-align:center; font-size:20px; font-weight:700; color:#0f172a; margin-bottom:16px;">❤️ Financial Health — Results</div>', unsafe_allow_html=True)
            render_health()
        elif tool == "advisor":
            st.markdown('<div style="text-align:center; font-size:20px; font-weight:700; color:#0f172a; margin-bottom:16px;">🤖 AI Advisor</div>', unsafe_allow_html=True)
            render_advisor()
        elif tool == "savings":
            st.markdown('<div style="text-align:center; font-size:20px; font-weight:700; color:#0f172a; margin-bottom:16px;">🎯 Savings Simulator — Results</div>', unsafe_allow_html=True)
            render_savings()
        elif tool == "forecast":
            st.markdown('<div style="text-align:center; font-size:20px; font-weight:700; color:#0f172a; margin-bottom:16px;">🔮 Forecast — Results</div>', unsafe_allow_html=True)
            render_forecast()
        elif tool == "add":
            st.markdown('<div style="text-align:center; font-size:20px; font-weight:700; color:#0f172a; margin-bottom:16px;">➕ Add Expense / Income</div>', unsafe_allow_html=True)
            render_add()
        elif tool == "upload":
            st.markdown('<div style="text-align:center; font-size:20px; font-weight:700; color:#0f172a; margin-bottom:16px;">📁 Upload CSV</div>', unsafe_allow_html=True)
            render_upload()
        else:
            st.markdown('<div style="text-align:center; font-size:20px; font-weight:700; color:#0f172a; margin-bottom:16px;">🔍 Leak Detector — Results</div>', unsafe_allow_html=True)
            render_leak()

    st.markdown('<div style="text-align:center; color:#94a3b8; font-size:12px; margin-top:10px;">↓ Quick Actions are below this result ↓</div>', unsafe_allow_html=True)

    section_label("Quick Actions")
    qcols = st.columns(3, gap="medium")
    tool_card(qcols[0], "🔮", "Forecast", "See next days spending prediction.", "forecast", "Open Forecast")
    tool_card(qcols[1], "➕", "Add Money", "Add a new expense or income.", "add", "Add Transaction")
    tool_card(qcols[2], "📁", "Upload CSV", "Import your bank statement file.", "upload", "Upload CSV")

else:
    render_mydata()

st.markdown('<div style="text-align:center; color:#94a3b8; font-size:13px; margin-top:28px;">SpendSense AI — Simple, clean and user friendly.</div>', unsafe_allow_html=True)

if st.session_state.get("animate_once"):
    st.session_state["animate_once"] = False
