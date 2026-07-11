"""run_all.py — full ML pipeline for the three case studies.
Preprocess -> EDA -> train multiple models -> evaluate -> save figures,
processed data, and a results/metrics.json used by the portfolio."""
import os, json, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import mllib as ml

sns.set_theme(style="whitegrid", palette="deep")
BASE = os.path.join(os.path.dirname(__file__), "..")
DATA, FIG, RES = f"{BASE}/data", f"{BASE}/figures", f"{BASE}/results"
for d in (FIG, RES): os.makedirs(d, exist_ok=True)
NAVY="#1f3b57"; TEAL="#2a9d8f"; AMBER="#e9a13b"; RED="#c1442e"
results = {}

def onehot(df, cols):
    return pd.get_dummies(df, columns=cols, drop_first=True)

def cap_outliers(s, k=3.0):
    lo, hi = s.quantile(0.01), s.quantile(0.99)
    return s.clip(lo, hi)

# ============================================================ CLASSIFICATION
def run_classification(name, csv, target, cat_cols, drop_cols, pos_label,
                       eda_pairs, title):
    print(f"\n=== {name} ===")
    df = pd.read_csv(csv)
    n0 = len(df)
    rep = {"rows": n0, "target": target,
           "positive_rate": round(df[target].mean(), 4),
           "missing_before": int(df.isna().sum().sum())}
    # ---- preprocessing
    df = df.drop(columns=drop_cols)
    rep["cols"] = df.shape[1]-1
    num_cols = [c for c in df.columns if c not in cat_cols + [target]]
    for c in num_cols:
        if df[c].isna().any():
            df[c] = df[c].fillna(df[c].median())
    for c in cat_cols:
        if df[c].isna().any():
            df[c] = df[c].fillna(df[c].mode()[0])
    for c in num_cols:
        df[c] = cap_outliers(df[c])
    rep["missing_after"] = int(df.isna().sum().sum())
    dfe = onehot(df, cat_cols)
    feats = [c for c in dfe.columns if c != target]
    X = dfe[feats].values.astype(float); y = dfe[target].values.astype(int)
    Xtr, Xte, ytr, yte = ml.train_test_split(X, y, 0.2, 42, stratify=y)
    sc = ml.StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)
    rep["train_n"], rep["test_n"] = len(ytr), len(yte)

    models = {}
    lr = ml.LogisticRegression().fit(Xtr_s, ytr)
    models["Logistic Regression"] = lr.predict_proba(Xte_s)
    dt = ml.DecisionTree("classification", max_depth=6, min_samples=40).fit(Xtr, ytr.astype(float))
    models["Decision Tree"] = dt.predict(Xte)
    rf = ml.RandomForest("classification", n_trees=40, max_depth=10, min_samples=15).fit(Xtr, ytr.astype(float))
    models["Random Forest"] = rf.predict(Xte)

    table = []
    for m, p in models.items():
        prec, rec, f1 = ml.precision_recall_f1(yte, p)
        table.append(dict(model=m, accuracy=round(ml.accuracy(yte,p),4),
                          precision=round(prec,4), recall=round(rec,4),
                          f1=round(f1,4), roc_auc=round(ml.roc_auc(yte,p),4)))
    rep["metrics"] = table
    best = max(table, key=lambda r: r["roc_auc"])["model"]
    rep["best_model"] = best
    rep["features"] = feats
    rep["feature_importance"] = dict(zip(feats, np.round(rf.feat_importance,4).tolist()))
    dfe.to_csv(f"{DATA}/{name}_processed.csv", index=False)

    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    raw = pd.read_csv(csv)
    ax[0,0].set_title(f"Target balance: {target}")
    vc = raw[target].value_counts().sort_index()
    ax[0,0].bar(["No","Yes"], vc.values, color=[TEAL, RED])
    for i,v in enumerate(vc.values): ax[0,0].text(i, v, str(v), ha="center", va="bottom")
    a,b = eda_pairs[0]
    for lab,col in [(0,TEAL),(1,RED)]:
        ax[0,1].hist(raw.loc[raw[target]==lab, a].dropna(), bins=30, alpha=0.6,
                     color=col, label=f"{target}={lab}")
    ax[0,1].set_title(f"{a} by {target}"); ax[0,1].legend(); ax[0,1].set_xlabel(a)
    a2,b2 = eda_pairs[1]
    sns.boxplot(data=raw, x=target, y=a2, ax=ax[1,0], hue=target, palette=[TEAL, RED], legend=False)
    ax[1,0].set_title(f"{a2} by {target}")
    numonly = raw[num_cols].select_dtypes(include=[np.number])
    sns.heatmap(numonly.corr(), ax=ax[1,1], cmap="coolwarm", center=0,
                cbar=False, xticklabels=True, yticklabels=True)
    ax[1,1].set_title("Numeric correlations"); ax[1,1].tick_params(labelsize=6)
    plt.suptitle(f"{title} — Exploratory Data Analysis", fontsize=13, weight="bold")
    plt.tight_layout(); plt.savefig(f"{FIG}/{name}_eda.png", dpi=130); plt.close()

    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    mods = [r["model"] for r in table]; aucs = [r["roc_auc"] for r in table]
    f1s = [r["f1"] for r in table]
    x = np.arange(len(mods)); w=0.35
    ax[0,0].bar(x-w/2, aucs, w, label="ROC-AUC", color=NAVY)
    ax[0,0].bar(x+w/2, f1s, w, label="F1", color=AMBER)
    ax[0,0].set_xticks(x); ax[0,0].set_xticklabels(mods, rotation=15, fontsize=8)
    ax[0,0].set_ylim(0,1); ax[0,0].legend(); ax[0,0].set_title("Model comparison")
    for m,p in models.items():
        fpr,tpr = ml.roc_curve(yte,p)
        ax[0,1].plot(fpr,tpr,label=f"{m} (AUC={ml.roc_auc(yte,p):.3f})")
    ax[0,1].plot([0,1],[0,1],"k--",alpha=0.4)
    ax[0,1].set_title("ROC curves"); ax[0,1].legend(fontsize=8)
    ax[0,1].set_xlabel("FPR"); ax[0,1].set_ylabel("TPR")
    pb = models[best]
    tp,tn,fp,fn = ml.confusion(yte, pb)
    cm = np.array([[tn,fp],[fn,tp]])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax[1,0],
                xticklabels=["Pred 0","Pred 1"], yticklabels=["True 0","True 1"])
    ax[1,0].set_title(f"Confusion — {best}")
    imp = pd.Series(rf.feat_importance, index=feats).sort_values()[-10:]
    ax[1,1].barh(imp.index, imp.values, color=TEAL)
    ax[1,1].set_title("Random Forest importance (top 10)"); ax[1,1].tick_params(labelsize=7)
    plt.suptitle(f"{title} — Modeling & Evaluation", fontsize=13, weight="bold")
    plt.tight_layout(); plt.savefig(f"{FIG}/{name}_models.png", dpi=130); plt.close()
    results[name] = rep
    print(pd.DataFrame(table).to_string(index=False))

# ============================================================ REGRESSION
def run_regression(name, csv, target, cat_cols, drop_cols, title):
    print(f"\n=== {name} ===")
    df = pd.read_csv(csv)
    rep = {"rows": len(df), "target": target,
           "target_mean": round(df[target].mean(),1),
           "missing_before": int(df.isna().sum().sum())}
    df = df.drop(columns=drop_cols)
    rep["cols"] = df.shape[1]-1
    num_cols = [c for c in df.columns if c not in cat_cols + [target]]
    for c in num_cols:
        if df[c].isna().any():
            df[c] = df[c].fillna(df[c].median())
    for c in cat_cols:
        if df[c].isna().any():
            df[c] = df[c].fillna(df[c].mode()[0])
    rep["missing_after"] = int(df.isna().sum().sum())
    dfe = onehot(df, cat_cols)
    feats = [c for c in dfe.columns if c != target]
    X = dfe[feats].values.astype(float); y = dfe[target].values.astype(float)
    Xtr, Xte, ytr, yte = ml.train_test_split(X, y, 0.2, 42)
    sc = ml.StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)
    rep["train_n"], rep["test_n"] = len(ytr), len(yte)

    preds = {}
    lin = ml.LinearRegression(l2=1.0).fit(Xtr_s, ytr); preds["Linear Regression"]=lin.predict(Xte_s)
    dt = ml.DecisionTree("regression", max_depth=8, min_samples=25).fit(Xtr, ytr); preds["Decision Tree"]=dt.predict(Xte)
    rf = ml.RandomForest("regression", n_trees=50, max_depth=12, min_samples=10).fit(Xtr, ytr); preds["Random Forest"]=rf.predict(Xte)

    table=[]
    for m,p in preds.items():
        mm = ml.regression_metrics(yte, p)
        table.append(dict(model=m, RMSE=round(mm["RMSE"],1), MAE=round(mm["MAE"],1),
                          R2=round(mm["R2"],4), MAPE=round(mm["MAPE"],2)))
    rep["metrics"]=table
    best=min(table, key=lambda r:r["RMSE"])["model"]; rep["best_model"]=best
    rep["features"]=feats
    rep["feature_importance"]=dict(zip(feats, np.round(rf.feat_importance,4).tolist()))
    dfe.to_csv(f"{DATA}/{name}_processed.csv", index=False)

    raw = pd.read_csv(csv)
    fig, ax = plt.subplots(2,2, figsize=(11,8))
    ax[0,0].hist(raw[target].dropna(), bins=40, color=TEAL); ax[0,0].set_title(f"Distribution of {target}")
    ax[0,1].scatter(raw["temperature_avg_f"], raw[target], s=8, alpha=0.4, color=NAVY)
    ax[0,1].set_title(f"{target} vs temperature"); ax[0,1].set_xlabel("temp (F)")
    dts = pd.to_datetime(raw["date"])
    ax[1,0].plot(dts, raw[target], lw=0.6, color=RED); ax[1,0].set_title("Demand over time")
    numonly = raw[num_cols].select_dtypes(include=[np.number])
    sns.heatmap(numonly.corr(), ax=ax[1,1], cmap="coolwarm", center=0, cbar=False)
    ax[1,1].set_title("Numeric correlations"); ax[1,1].tick_params(labelsize=6)
    plt.suptitle(f"{title} — Exploratory Data Analysis", fontsize=13, weight="bold")
    plt.tight_layout(); plt.savefig(f"{FIG}/{name}_eda.png", dpi=130); plt.close()

    fig, ax = plt.subplots(2,2, figsize=(11,8))
    mods=[r["model"] for r in table]; r2s=[r["R2"] for r in table]; rmses=[r["RMSE"] for r in table]
    ax[0,0].bar(mods, r2s, color=NAVY); ax[0,0].set_ylim(0,1); ax[0,0].set_title("R² by model")
    ax[0,0].tick_params(axis='x', labelrotation=15, labelsize=8)
    for i,v in enumerate(r2s): ax[0,0].text(i,v,f"{v:.3f}",ha="center",va="bottom",fontsize=8)
    pb=preds[best]
    ax[0,1].scatter(yte, pb, s=10, alpha=0.4, color=TEAL)
    lims=[yte.min(), yte.max()]; ax[0,1].plot(lims,lims,"k--",alpha=0.5)
    ax[0,1].set_title(f"Predicted vs actual — {best}"); ax[0,1].set_xlabel("actual"); ax[0,1].set_ylabel("predicted")
    resid = yte - pb
    ax[1,0].scatter(pb, resid, s=10, alpha=0.4, color=AMBER); ax[1,0].axhline(0,color="k",ls="--")
    ax[1,0].set_title("Residuals vs predicted"); ax[1,0].set_xlabel("predicted")
    imp = pd.Series(rf.feat_importance, index=feats).sort_values()[-10:]
    ax[1,1].barh(imp.index, imp.values, color=TEAL); ax[1,1].set_title("RF importance (top 10)")
    ax[1,1].tick_params(labelsize=7)
    plt.suptitle(f"{title} — Modeling & Evaluation", fontsize=13, weight="bold")
    plt.tight_layout(); plt.savefig(f"{FIG}/{name}_models.png", dpi=130); plt.close()
    results[name]=rep
    print(pd.DataFrame(table).to_string(index=False))

run_classification(
    "citizens_bank", f"{DATA}/citizens_bank_loans_raw.csv", "default",
    cat_cols=["home_ownership","loan_purpose","region"],
    drop_cols=["customer_id"], pos_label=1,
    eda_pairs=[("credit_score","credit_score"),("debt_to_income","debt_to_income")],
    title="Citizens Bank — Loan Default Prediction")

run_regression(
    "eversource", f"{DATA}/eversource_demand_raw.csv", "peak_demand_mw",
    cat_cols=["season"], drop_cols=["date"],
    title="Eversource — Peak Electricity Demand Forecasting")

run_classification(
    "gateway", f"{DATA}/gateway_churn_raw.csv", "churn",
    cat_cols=["contract_type","payment_method"],
    drop_cols=["customer_id"], pos_label=1,
    eda_pairs=[("tenure_months","tenure_months"),("monthly_charges","monthly_charges")],
    title="Gateway — Customer Churn Prediction")

with open(f"{RES}/metrics.json","w") as f:
    json.dump(results, f, indent=2)
print("\nSaved metrics.json and all figures.")
