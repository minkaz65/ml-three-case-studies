"""generate_data.py — create realistic synthetic datasets for the three case
studies and save raw CSVs to ../data/. Reproducible via fixed seeds."""
import numpy as np, pandas as pd, os
OUT = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(OUT, exist_ok=True)

def sigmoid(z): return 1/(1+np.exp(-z))

# ============================================================ 1. CITIZENS BANK
def citizens_bank(n=4000, seed=1):
    rng = np.random.default_rng(seed)
    age = rng.normal(45, 13, n).clip(18, 85).round()
    income = rng.lognormal(11.0, 0.5, n).clip(15000, 400000).round(-2)
    credit_score = rng.normal(690, 65, n).clip(300, 850).round()
    employ_years = rng.gamma(2.0, 3.0, n).clip(0, 40).round(1)
    loan_amount = (income * rng.uniform(0.1, 0.9, n)).clip(2000, 300000).round(-2)
    term = rng.choice([36, 60], n, p=[0.55, 0.45])
    dti = (rng.normal(22, 9, n)).clip(2, 60).round(1)
    open_acc = rng.poisson(9, n).clip(1, 40)
    delinq = rng.poisson(0.4, n).clip(0, 8)
    rate = (6 + (720 - credit_score) * 0.02 + dti * 0.05 +
            rng.normal(0, 1.2, n)).clip(3.5, 29).round(2)
    home = rng.choice(["RENT", "MORTGAGE", "OWN"], n, p=[0.40, 0.45, 0.15])
    purpose = rng.choice(
        ["debt_consolidation", "credit_card", "home_improvement",
         "major_purchase", "small_business", "medical"],
        n, p=[0.42, 0.22, 0.14, 0.10, 0.07, 0.05])
    region = rng.choice(["Northeast", "Midwest", "South", "West"], n,
                        p=[0.35, 0.2, 0.25, 0.2])
    # latent default risk
    z = (-3.0
         + (700 - credit_score) * 0.010
         + (dti - 20) * 0.045
         + delinq * 0.55
         + (rate - 10) * 0.06
         + (loan_amount / income) * 0.9
         + (home == "RENT") * 0.35
         + (purpose == "small_business") * 0.5
         + (employ_years < 2) * 0.4
         - (age - 45) * 0.006)
    p = sigmoid(z + rng.normal(0, 0.4, n))
    default = (rng.uniform(size=n) < p).astype(int)
    df = pd.DataFrame(dict(
        customer_id=np.arange(100000, 100000 + n),
        age=age, annual_income=income, employment_years=employ_years,
        home_ownership=home, loan_amount=loan_amount, loan_term_months=term,
        interest_rate=rate, debt_to_income=dti, credit_score=credit_score,
        num_open_accounts=open_acc, num_delinquencies_2yr=delinq,
        loan_purpose=purpose, region=region, default=default))
    # inject missingness + outliers
    for col, frac in [("annual_income", 0.04), ("employment_years", 0.06),
                      ("debt_to_income", 0.03), ("credit_score", 0.02)]:
        m = rng.uniform(size=n) < frac
        df.loc[m, col] = np.nan
    out = rng.choice(n, 15, replace=False)
    df.loc[out, "annual_income"] = df.loc[out, "annual_income"] * 8  # data-entry outliers
    return df

# ============================================================ 2. EVERSOURCE
def eversource(n=1461, seed=2):  # ~4 years of daily data
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2021-01-01", periods=n, freq="D")
    doy = dates.dayofyear.values
    dow = dates.dayofweek.values
    month = dates.month.values
    # seasonal temperature (New England), F
    temp = (52 - 22 * np.cos(2*np.pi*(doy-20)/365) + rng.normal(0, 5, n)).round(1)
    tmax = (temp + rng.uniform(5, 14, n)).round(1)
    humidity = (60 + 15*np.sin(2*np.pi*(doy)/365) + rng.normal(0, 8, n)).clip(20, 100).round()
    is_weekend = (dow >= 5).astype(int)
    holidays = {(1,1),(7,4),(12,25),(11,26),(9,6),(5,31)}
    is_holiday = np.array([1 if (m,d) in holidays else 0
                           for m,d in zip(month, dates.day.values)])
    hdd = np.clip(65 - temp, 0, None).round(1)   # heating degree days
    cdd = np.clip(temp - 65, 0, None).round(1)   # cooling degree days
    season = pd.cut(month, [0,2,5,8,11,12],
                    labels=["Winter","Spring","Summer","Fall","Winter"],
                    ordered=False).astype(str)
    econ = (100 + np.linspace(0, 6, n) + rng.normal(0, 1.0, n)).round(1)  # growth trend
    # peak demand (MW): U-shaped in temperature (heating + cooling)
    demand = (3200
              + cdd * 62
              + hdd * 28
              + (humidity - 60) * 4
              - is_weekend * 240
              - is_holiday * 380
              + (econ - 100) * 30
              + rng.normal(0, 90, n))
    demand = demand.clip(2500, None).round(1)
    df = pd.DataFrame(dict(
        date=dates.astype(str), day_of_week=dow, month=month, season=season,
        is_weekend=is_weekend, is_holiday=is_holiday,
        temperature_avg_f=temp, temperature_max_f=tmax, humidity_pct=humidity,
        heating_degree_days=hdd, cooling_degree_days=cdd,
        economic_index=econ, peak_demand_mw=demand))
    # lag feature (prior day demand)
    df["prior_day_demand_mw"] = df["peak_demand_mw"].shift(1)
    df.loc[0, "prior_day_demand_mw"] = df["peak_demand_mw"].iloc[0]
    # missingness (sensor gaps) + an outlier storm day
    for col, frac in [("humidity_pct", 0.03), ("temperature_avg_f", 0.02)]:
        m = rng.uniform(size=n) < frac
        df.loc[m, col] = np.nan
    storm = rng.choice(n, 6, replace=False)
    df.loc[storm, "peak_demand_mw"] = df.loc[storm, "peak_demand_mw"] * 1.4
    return df

# ============================================================ 3. GATEWAY (churn)
def gateway(n=4200, seed=3):
    rng = np.random.default_rng(seed)
    tenure = rng.integers(1, 73, n)
    contract = rng.choice(["Month-to-month","One year","Two year"], n,
                          p=[0.55, 0.25, 0.20])
    monthly = (rng.normal(70, 25, n)).clip(20, 160).round(2)
    total = (monthly * tenure * rng.uniform(0.9, 1.05, n)).round(2)
    payment = rng.choice(
        ["Electronic check","Mailed check","Bank transfer","Credit card"],
        n, p=[0.35, 0.18, 0.22, 0.25])
    autopay = np.isin(payment, ["Bank transfer","Credit card"]).astype(int)
    tickets = rng.poisson(1.6, n).clip(0, 15)
    usage = rng.gamma(3.0, 60.0, n).clip(1, 900).round(1)
    premium = rng.choice([0,1], n, p=[0.7, 0.3])
    num_services = rng.integers(1, 7, n)
    satisfaction = rng.integers(1, 11, n)
    age = rng.normal(43, 15, n).clip(18, 90).round()
    z = (-0.4
         + (contract == "Month-to-month") * 1.3
         - (contract == "Two year") * 1.0
         - tenure * 0.03
         + (monthly - 70) * 0.012
         + tickets * 0.22
         - satisfaction * 0.28
         - autopay * 0.5
         - premium * 0.35
         + (payment == "Electronic check") * 0.4
         - (num_services - 3) * 0.15)
    p = sigmoid(z + rng.normal(0, 0.4, n))
    churn = (rng.uniform(size=n) < p).astype(int)
    df = pd.DataFrame(dict(
        customer_id=np.arange(500000, 500000+n),
        age=age, tenure_months=tenure, contract_type=contract,
        payment_method=payment, autopay=autopay, monthly_charges=monthly,
        total_charges=total, num_support_tickets=tickets,
        avg_monthly_usage_gb=usage, has_premium_support=premium,
        num_services=num_services, satisfaction_score=satisfaction,
        churn=churn))
    for col, frac in [("total_charges", 0.03), ("avg_monthly_usage_gb", 0.05),
                      ("satisfaction_score", 0.04)]:
        m = rng.uniform(size=n) < frac
        df.loc[m, col] = np.nan
    return df

if __name__ == "__main__":
    cb = citizens_bank(); cb.to_csv(f"{OUT}/citizens_bank_loans_raw.csv", index=False)
    ev = eversource();    ev.to_csv(f"{OUT}/eversource_demand_raw.csv", index=False)
    gw = gateway();       gw.to_csv(f"{OUT}/gateway_churn_raw.csv", index=False)
    print("Citizens Bank:", cb.shape, "default rate:", round(cb.default.mean(),3))
    print("Eversource:", ev.shape, "mean demand:", round(ev.peak_demand_mw.mean(),1))
    print("Gateway:", gw.shape, "churn rate:", round(gw.churn.mean(),3))
