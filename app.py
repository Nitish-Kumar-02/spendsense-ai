import os
import io
import hashlib
from datetime import timedelta
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="SpendSense AI", page_icon="💰", layout="wide")
DATA = "data/transactions.csv"
MODELS = {"category": "models/category_model.pkl", "anomaly": "models/anomaly_model.pkl", "forecast": "models/forecast_model.pkl", "health": "models/health_model.pkl", "category_map": "models/category_map.pkl"}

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

def forecast_features(history, target_date):
    return np.array([[history[-1], history[-7], float(np.mean(history[-7:])), target_date.weekday(), target_date.day]], dtype=float)

def clean_csv(raw):
    df = raw.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    df = df.rename(columns={"particulars": "description", "narration": "description", "txn_date": "date", "value_date": "date", "merchant_name": "merchant", "payee": "merchant"})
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
        df["type"] = "Expense"
    df["merchant"] = df["merchant"].fillna(df["description"]).astype(str)
    df["description"] = df["description"].fillna(df["merchant"]).astype(str)
    df["category"] = df["category"].fillna("Unknown").astype(str)
    df["type"] = df["type"].fillna("Expense").astype(str)
    return df[["date", "merchant", "description", "category", "amount", "type"]].sort_values("date").reset_index(drop=True)

@st.cache_resource
def load_models():
    m = {}
    for k, p in MODELS.items():
        if os.path.exists(p):
            m[k] = joblib.load(p)
    return m

@st.cache_data
def load_data():
    return pd.read_csv(DATA, parse_dates=["date"]).sort_values("date")

def save_data(new_df):
    new_df.sort_values("date").to_csv(DATA, index=False)
    load_data.clear()

models = load_models()
if len(models) < len(MODELS) or not os.path.exists(DATA):
    st.error("Models missing. Run: py train_models.py")
    st.stop()

df = load_data()
income_total = float(df.loc[df["type"] == "Income", "amount"].sum()) if not df.empty else 0.0
expense_total = float(df.loc[df["type"] == "Expense", "amount"].sum()) if not df.empty else 0.0

st.sidebar.title("SpendSense AI")
page = st.sidebar.radio("Navigation", ["Dashboard", "Add Transaction", "Upload CSV", "Leak Detector", "Forecast", "Financial Health", "AI Advisor", "Savings Simulator"])
st.sidebar.metric("Total Savings", format_inr(income_total - expense_total))
st.sidebar.caption("Demo project. Not financial advice.")

if page == "Dashboard":
    st.title("Dashboard")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Income", format_inr(income_total))
    c2.metric("Total Expenses", format_inr(expense_total))
    c3.metric("Total Savings", format_inr(income_total - expense_total))
    c4.metric("Savings Rate", f"{((income_total-expense_total)/income_total*100 if income_total else 0):.1f}%")
    monthly = monthly_summary(df)
    st.plotly_chart(px.line(monthly, x="month", y=["income", "expense"], markers=True, title="Monthly Income vs Expenses"), use_container_width=True)
    expenses = df[df["type"] == "Expense"]
    left, right = st.columns(2)
    with left:
        if not expenses.empty:
            st.plotly_chart(px.pie(expenses, values="amount", names="category", hole=0.4, title="Spending by Category"), use_container_width=True)
    with right:
        if not expenses.empty:
            top = expenses.groupby("merchant")["amount"].sum().reset_index().nlargest(8, "amount").sort_values("amount")
            st.plotly_chart(px.bar(top, x="amount", y="merchant", orientation="h", title="Top Merchants"), use_container_width=True)
    st.subheader("Recent Transactions")
    recent = df.sort_values("date", ascending=False).head(15).copy()
    recent["date"] = recent["date"].dt.date
    st.dataframe(recent, use_container_width=True)

elif page == "Add Transaction":
    st.title("Add Transaction")
    st.write("Category is predicted automatically by the ML model.")
    with st.form("txn"):
        merchant = st.text_input("Merchant", "Zomato")
        desc = st.text_input("Description", "UPI payment to Zomato")
        amount = st.number_input("Amount", min_value=1.0, step=10.0)
        ttype = st.selectbox("Type", ["Expense", "Income"])
        tdate = st.date_input("Date", value=pd.Timestamp.now().date())
        submitted = st.form_submit_button("Save Transaction")
    if submitted:
        if ttype == "Expense":
            category = str(models["category"].predict([f"{merchant} {desc}".lower()])[0])
        elif "salary" in desc.lower():
            category = "Salary"
        else:
            category = "Other Income"
        row = pd.DataFrame([{"date": pd.to_datetime(tdate), "merchant": merchant, "description": desc, "category": category, "amount": float(amount), "type": ttype}])
        save_data(pd.concat([df, row], ignore_index=True))
        st.success(f"Saved. AI category: {category}")

elif page == "Upload CSV":
    st.title("Upload CSV")
    st.write("Columns: date, merchant, description, category, amount, type")
    template = pd.DataFrame([{"date": "2026-01-05", "merchant": "Zomato", "description": "UPI payment to Zomato", "category": "Unknown", "amount": 650, "type": "Expense"}])
    st.download_button("Download template", data=template.to_csv(index=False).encode("utf-8"), file_name="template.csv", mime="text/csv")
    up = st.file_uploader("Choose CSV", type=["csv"])
    if up is not None:
        raw = up.getvalue()
        try:
            cleaned = clean_csv(pd.read_csv(io.BytesIO(raw)))
        except Exception as e:
            st.error(str(e))
            cleaned = None
        if cleaned is not None:
            if cleaned.empty:
                st.warning("No valid rows found")
            else:
                st.success(f"Found {len(cleaned)} rows")
                preview = cleaned.head(50).copy()
                preview["date"] = preview["date"].dt.date
                st.dataframe(preview, use_container_width=True)
                file_hash = hashlib.sha256(raw).hexdigest()
                if st.session_state.get("upload_hash") == file_hash:
                    st.success("Already saved for this session")
                elif st.button("Save rows", type="primary"):
                    rows = cleaned.copy()
                    mask = rows["category"].astype(str).str.strip().str.lower().isin(["", "unknown", "other"])
                    if mask.any():
                        texts = (rows.loc[mask, "merchant"].astype(str) + " " + rows.loc[mask, "description"].astype(str)).str.lower()
                        rows.loc[mask, "category"] = models["category"].predict(texts).astype(str)
                    save_data(pd.concat([df, rows], ignore_index=True))
                    st.session_state["upload_hash"] = file_hash
                    st.success("CSV saved successfully")

elif page == "Leak Detector":
    st.title("Money Leak Detector")
    expenses = df[df["type"] == "Expense"].copy()
    months = max(df["date"].dt.to_period("M").nunique(), 1)
    st.subheader("Average Monthly by Category")
    avg = (expenses.groupby("category")["amount"].sum() / months).sort_values(ascending=False)
    st.dataframe(avg.rename("Average Monthly Amount").reset_index(), use_container_width=True)
    st.subheader("Subscriptions")
    subs = expenses[expenses["category"] == "Subscriptions"]
    if subs.empty:
        st.info("No subscriptions found")
    else:
        summary = subs.groupby("merchant")["amount"].agg(["sum", "count"]).reset_index().sort_values("sum", ascending=False)
        st.metric("Monthly Subscriptions", format_inr(summary["sum"].sum() / months))
        st.dataframe(summary, use_container_width=True)
    st.subheader("Unusual Transactions")
    a = expenses.copy()
    a["hour"] = a["date"].dt.hour
    a["weekday"] = a["date"].dt.weekday
    a["category_code"] = a["category"].map(models["category_map"]).fillna(-1).astype(int)
    a = a[models["anomaly"].predict(a[["amount", "hour", "weekday", "category_code"]].values) == -1].sort_values("amount", ascending=False)
    if a.empty:
        st.success("No unusual transactions detected")
    else:
        st.warning(f"Found {len(a)} unusual transactions")
        disp = a[["date", "merchant", "description", "category", "amount"]].copy()
        disp["date"] = disp["date"].dt.date
        st.dataframe(disp, use_container_width=True)

elif page == "Forecast":
    st.title("30-Day Forecast")
    daily = daily_series(df)
    if len(daily) < 14:
        st.warning("Need at least 14 days of expense history")
    else:
        history = list(daily.values.astype(float))
        last = daily.index.max()
        dates = []
        preds = []
        for day in range(1, 31):
            td = last + timedelta(days=day)
            p = max(float(models["forecast"].predict(forecast_features(history, td))[0]), 0.0)
            dates.append(td)
            preds.append(p)
            history.append(p)
        fig = go.Figure()
        h = daily.tail(60)
        fig.add_trace(go.Scatter(x=h.index, y=h.values, mode="lines", name="Historical"))
        fig.add_trace(go.Scatter(x=dates, y=preds, mode="lines+markers", name="Forecast", line=dict(color="red", dash="dash")))
        fig.update_layout(title="Daily Spending Forecast")
        st.plotly_chart(fig, use_container_width=True)
        salary_rows = df[df["category"] == "Salary"]
        salary = float(salary_rows["amount"].iloc[-1]) if not salary_rows.empty else 60000
        rent_rows = df[df["category"] == "Rent"]
        rent = float(rent_rows["amount"].iloc[-1]) if not rent_rows.empty else 0
        total = float(np.sum(preds))
        c1, c2, c3 = st.columns(3)
        c1.metric("Predicted 30 Days", format_inr(total))
        c2.metric("Daily Average", format_inr(total / 30))
        c3.metric("After Salary and Rent", format_inr(salary - rent - total))

elif page == "Financial Health":
    st.title("Financial Health Score")
    monthly = monthly_summary(df)
    if not monthly.empty:
        latest = monthly.iloc[-1]
        def_sr = float(np.clip(latest["savings_rate"], 0, 60))
        def_er = float(np.clip(latest["expense"] / latest["income"] * 100 if latest["income"] > 0 else 80, 0, 120))
    else:
        def_sr = 22.0
        def_er = 68.0
    sr = st.slider("Savings Rate (%)", 0, 60, int(def_sr))
    er = st.slider("Expense Ratio (%)", 0, 120, int(def_er))
    cu = st.slider("Credit Utilization (%)", 0, 100, 35)
    ot = st.slider("On-time Payments (%)", 0, 100, 90)
    inv = st.slider("Investment Ratio (%)", 0, 50, 15)
    em = st.slider("Emergency Fund (months)", 0.0, 12.0, 3.0, step=0.5)
    if st.button("Calculate", type="primary"):
        label = str(models["health"].predict(np.array([[sr, er, cu, ot, inv, em]], dtype=float))[0])
        score = float(np.clip(sr * 1.2 + (100 - er) * 0.35 + (100 - cu) * 0.25 + ot * 0.25 + inv * 0.4 + em * 2, 0, 100))
        left, right = st.columns(2)
        with left:
            st.plotly_chart(go.Figure(go.Indicator(mode="gauge+number", value=score, title={"text": "Health Score"}, gauge={"axis": {"range": [0, 100]}})), use_container_width=True)
        with right:
            st.metric("Label", label)
            if cu > 50:
                st.write("Reduce credit utilization below 30%")
            if sr < 20:
                st.write("Increase savings rate to at least 20%")
            if em < 3:
                st.write("Build a 3-month emergency fund")
            if inv < 10:
                st.write("Start a small recurring investment")
            if sr >= 20 and cu <= 30:
                st.write("Strong habits, maintain consistency")
    st.caption("Educational score, not financial advice")

elif page == "AI Advisor":
    st.title("AI Money Advisor")
    expenses = df[df["type"] == "Expense"].copy()
    last30 = expenses[expenses["date"] >= df["date"].max() - timedelta(days=30)]
    months = max(df["date"].dt.to_period("M").nunique(), 1)
    if not last30.empty:
        grouped = last30.groupby("category")["amount"].sum().sort_values(ascending=False)
        top_cat = str(grouped.index[0])
        top_amt = float(grouped.iloc[0])
    else:
        top_cat = "Unknown"
        top_amt = 0.0
    food = float(last30.loc[last30["category"] == "Food Delivery", "amount"].sum())
    subs_m = float(expenses.loc[expenses["category"] == "Subscriptions", "amount"].sum() / months)
    salary_rows = df[df["category"] == "Salary"]
    salary = float(salary_rows["amount"].iloc[-1]) if not salary_rows.empty else 60000
    daily_avg = float(daily_series(df).tail(30).mean())
    monthly = monthly_summary(df)
    latest_sr = float(monthly.iloc[-1]["savings_rate"]) if not monthly.empty else 0.0
    with st.form("advisor"):
        question = st.text_input("Ask about your money")
        asked = st.form_submit_button("Ask Advisor")
    if asked and question:
        q = question.lower()
        if "food" in q:
            answer = f"You spent {format_inr(food)} on food delivery in last 30 days. Cutting 20% saves {format_inr(food * 0.2)}/month."
        elif "subscription" in q:
            answer = f"Subscriptions cost about {format_inr(subs_m)} per month."
        elif "save" in q or "saving" in q or "goal" in q:
            answer = f"Save 20% of salary = {format_inr(salary * 0.2)} per month. Automate on salary day."
        elif "forecast" in q or "next month" in q or "future" in q:
            answer = f"Daily average is {format_inr(daily_avg)}. Next 30 days approx {format_inr(daily_avg * 30)}."
        elif "health" in q or "score" in q:
            answer = f"Latest savings rate is {latest_sr:.1f}%. See Financial Health page."
        elif "spend" in q or "where" in q or "category" in q:
            answer = f"Biggest category: {top_cat} at {format_inr(top_amt)} in last 30 days."
        else:
            answer = f"Top category is {top_cat}. Food {format_inr(food)} (30d), subscriptions {format_inr(subs_m)}/month. Cut top category 10% and save it."
        with st.chat_message("assistant"):
            st.write(answer)

elif page == "Savings Simulator":
    st.title("Savings Simulator")
    expenses = df[df["type"] == "Expense"]
    months = max(df["date"].dt.to_period("M").nunique(), 1)
    cat_monthly = expenses.groupby("category")["amount"].sum() / months
    def avg_for(cat):
        return float(cat_monthly.get(cat, 0))
    food_cut = st.slider("Cut Food Delivery (%)", 0, 80, 30)
    shop_cut = st.slider("Cut Shopping (%)", 0, 80, 25)
    ent_cut = st.slider("Cut Entertainment (%)", 0, 80, 25)
    monthly_save = avg_for("Food Delivery") * food_cut / 100 + avg_for("Shopping") * shop_cut / 100 + avg_for("Entertainment") * ent_cut / 100
    balance = 0.0
    yearly = [0.0]
    rate = 0.07 / 12
    for month in range(1, 121):
        balance = balance * (1 + rate) + monthly_save
        if month % 12 == 0:
            yearly.append(balance)
    c1, c2, c3 = st.columns(3)
    c1.metric("Monthly Saving", format_inr(monthly_save))
    c2.metric("Yearly Saving", format_inr(monthly_save * 12))
    c3.metric("10-Year Value @ 7%", format_inr(balance))
    st.markdown(r"$$FV = P \left[\frac{(1+r)^n - 1}{r}\right]$$")
    fig = px.line(x=list(range(11)), y=yearly, markers=True, title="Growth of Monthly Savings")
    fig.update_layout(xaxis_title="Year", yaxis_title="Value (INR)")
    st.plotly_chart(fig, use_container_width=True)

st.caption("SpendSense AI - Streamlit, Scikit-learn, Pandas, Plotly")
