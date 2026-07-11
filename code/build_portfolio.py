"""build_portfolio.py — compile the submission-ready PDF portfolio."""
import json, os
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, PageBreak,
    Table, TableStyle, Image, HRFlowable, KeepTogether)

BASE = os.path.join(os.path.dirname(__file__), "..")
FIG, RES = f"{BASE}/figures", f"{BASE}/results"
metrics = json.load(open(f"{RES}/metrics.json"))
OUT = f"{BASE}/ML_Portfolio_Three_Case_Studies.pdf"

NAVY = colors.HexColor("#1f3b57"); TEAL = colors.HexColor("#2a9d8f")
AMBER = colors.HexColor("#e9a13b"); LIGHT = colors.HexColor("#eef3f6")
GREY = colors.HexColor("#5b6b78")

ss = getSampleStyleSheet()
def style(name, **kw):
    return ParagraphStyle(name, parent=ss["Normal"], **kw)
H1 = style("H1", fontName="Helvetica-Bold", fontSize=20, textColor=NAVY, spaceAfter=10, spaceBefore=6, leading=24)
H2 = style("H2", fontName="Helvetica-Bold", fontSize=14, textColor=NAVY, spaceAfter=6, spaceBefore=14, leading=17)
H3 = style("H3", fontName="Helvetica-Bold", fontSize=11.5, textColor=TEAL, spaceAfter=4, spaceBefore=8)
BODY = style("BODY", fontSize=10, leading=15, alignment=TA_JUSTIFY, spaceAfter=6)
SMALL = style("SMALL", fontSize=8.5, leading=11, textColor=GREY)
CAP = style("CAP", fontSize=8.5, leading=11, textColor=GREY, alignment=TA_CENTER, spaceAfter=10)
CELL = style("CELL", fontSize=8.3, leading=10.5)
CELLB = style("CELLB", fontSize=8.3, leading=10.5, fontName="Helvetica-Bold", textColor=colors.white)
TITLE = style("TITLE", fontName="Helvetica-Bold", fontSize=30, textColor=NAVY, alignment=TA_CENTER, leading=36)
SUB = style("SUB", fontSize=14, textColor=GREY, alignment=TA_CENTER, leading=20)

story = []
def hr(c=TEAL, w=1.2): story.append(HRFlowable(width="100%", thickness=w, color=c, spaceBefore=4, spaceAfter=8))
def p(t, s=BODY): story.append(Paragraph(t, s))
def sp(h=8): story.append(Spacer(1, h))

def var_table(rows):
    header = ["Variable", "Type", "Description"]
    data = [[Paragraph(h, CELLB) for h in header]]
    for r in rows:
        data.append([Paragraph(str(c), CELL) for c in r])
    t = Table(data, colWidths=[1.5*inch, 0.85*inch, 4.15*inch], repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND",(0,0),(-1,0),NAVY),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white, LIGHT]),
        ("GRID",(0,0),(-1,-1),0.4,colors.HexColor("#c7d2da")),
        ("VALIGN",(0,0),(-1,-1),"TOP"),
        ("TOPPADDING",(0,0),(-1,-1),3),("BOTTOMPADDING",(0,0),(-1,-1),3),
        ("LEFTPADDING",(0,0),(-1,-1),5),("RIGHTPADDING",(0,0),(-1,-1),5)]))
    return t

def metrics_table_cls(rows):
    header = ["Model","Accuracy","Precision","Recall","F1","ROC-AUC"]
    data=[[Paragraph(h,CELLB) for h in header]]
    best = max(rows, key=lambda r:r["roc_auc"])["model"]
    for r in rows:
        vals=[r["model"], f'{r["accuracy"]:.3f}', f'{r["precision"]:.3f}',
              f'{r["recall"]:.3f}', f'{r["f1"]:.3f}', f'{r["roc_auc"]:.3f}']
        data.append([Paragraph(v, CELL) for v in vals])
    t=Table(data, colWidths=[1.7*inch]+[0.83*inch]*5, repeatRows=1)
    stylecmds=[("BACKGROUND",(0,0),(-1,0),NAVY),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white, LIGHT]),
        ("GRID",(0,0),(-1,-1),0.4,colors.HexColor("#c7d2da")),
        ("VALIGN",(0,0),(-1,-1),"MIDDLE"),("ALIGN",(1,0),(-1,-1),"CENTER"),
        ("TOPPADDING",(0,0),(-1,-1),4),("BOTTOMPADDING",(0,0),(-1,-1),4)]
    for i,r in enumerate(rows,1):
        if r["model"]==best: stylecmds.append(("BACKGROUND",(0,i),(-1,i),colors.HexColor("#d8f0ea")))
    t.setStyle(TableStyle(stylecmds)); return t, best

def metrics_table_reg(rows):
    header=["Model","RMSE (MW)","MAE (MW)","R²","MAPE (%)"]
    data=[[Paragraph(h,CELLB) for h in header]]
    best=min(rows,key=lambda r:r["RMSE"])["model"]
    for r in rows:
        vals=[r["model"], f'{r["RMSE"]:.1f}', f'{r["MAE"]:.1f}', f'{r["R2"]:.3f}', f'{r["MAPE"]:.2f}']
        data.append([Paragraph(v,CELL) for v in vals])
    t=Table(data,colWidths=[1.7*inch,1.05*inch,1.05*inch,0.95*inch,1.05*inch],repeatRows=1)
    stylecmds=[("BACKGROUND",(0,0),(-1,0),NAVY),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,LIGHT]),
        ("GRID",(0,0),(-1,-1),0.4,colors.HexColor("#c7d2da")),
        ("ALIGN",(1,0),(-1,-1),"CENTER"),("VALIGN",(0,0),(-1,-1),"MIDDLE"),
        ("TOPPADDING",(0,0),(-1,-1),4),("BOTTOMPADDING",(0,0),(-1,-1),4)]
    for i,r in enumerate(rows,1):
        if r["model"]==best: stylecmds.append(("BACKGROUND",(0,i),(-1,i),colors.HexColor("#d8f0ea")))
    t.setStyle(TableStyle(stylecmds)); return t, best

def figure(path, w=6.6*inch, cap=None):
    from PIL import Image as PImage
    try:
        iw, ih = PImage.open(path).size
        h = w*ih/iw
    except Exception:
        h = w*0.66
    story.append(Image(path, width=w, height=h))
    if cap: story.append(Paragraph(cap, CAP))

# ============================================================ TITLE PAGE
sp(90)
p("Machine Learning Portfolio", TITLE)
sp(6)
p("Three Industry Case Studies in Applied Predictive Modeling", SUB)
sp(30)
story.append(HRFlowable(width="60%", thickness=2, color=TEAL, hAlign="CENTER"))
sp(24)
p("<b>Citizens Bank</b> &nbsp;•&nbsp; Loan Default Risk (Classification)", SUB)
sp(4)
p("<b>Eversource</b> &nbsp;•&nbsp; Peak Electricity Demand (Regression)", SUB)
sp(4)
p("<b>Gateway</b> &nbsp;•&nbsp; Customer Churn (Classification)", SUB)
sp(60)
p("Prepared with an end-to-end, reproducible pipeline covering data generation, "
  "preprocessing, exploratory analysis, model training, and evaluation.", style("x",fontSize=10.5,alignment=TA_CENTER,textColor=GREY,leading=15))
sp(50)
p("July 2026", style("d",fontSize=11,alignment=TA_CENTER,textColor=NAVY))
story.append(PageBreak())

# ============================================================ 1. OVERVIEW
p("1. Portfolio Overview", H1); hr()
p("This portfolio demonstrates a complete machine-learning workflow applied to three "
  "companies drawn from distinct industries — retail banking, electric utilities, and "
  "subscription services. Each case study follows the same disciplined pipeline so the "
  "methodology is directly comparable across very different data and prediction tasks. "
  "The three problems were chosen to exercise the two core supervised-learning families: "
  "<b>binary classification</b> (Citizens Bank and Gateway) and <b>regression</b> (Eversource).")
p("Because the underlying customer and operational data of these companies is proprietary "
  "and privacy-sensitive, every dataset used here is <b>synthetically generated</b> with "
  "realistic distributions and domain-informed relationships between variables. The data "
  "is fully reproducible from fixed random seeds, and the generation logic is documented "
  "in the accompanying <font face='Courier'>generate_data.py</font> script. This lets the "
  "portfolio focus on methodology — especially data preprocessing — without any confidentiality concerns.")

p("Common methodology", H2)
p("Each case study proceeds through the following stages, mirroring the industry-standard "
  "CRISP-DM framework:")
steps = [
 ("Business framing","Define the prediction target and why it matters commercially."),
 ("Data overview","Describe the dataset, sample size, and each variable's meaning and type."),
 ("Data preprocessing","Handle missing values, treat outliers, encode categoricals, scale features, and split train/test — the emphasis of this portfolio."),
 ("Exploratory analysis","Visualise target balance, key relationships, and correlations."),
 ("Modeling","Train three complementary models and compare them on held-out data."),
 ("Evaluation","Select the best model on the primary metric and interpret drivers."),
]
sd=[[Paragraph(f"<b>{a}</b>",CELL),Paragraph(b,CELL)] for a,b in steps]
st=Table(sd,colWidths=[1.4*inch,5.1*inch])
st.setStyle(TableStyle([("ROWBACKGROUNDS",(0,0),(-1,-1),[colors.white,LIGHT]),
    ("GRID",(0,0),(-1,-1),0.4,colors.HexColor("#c7d2da")),("VALIGN",(0,0),(-1,-1),"TOP"),
    ("TOPPADDING",(0,0),(-1,-1),4),("BOTTOMPADDING",(0,0),(-1,-1),4),
    ("LEFTPADDING",(0,0),(-1,-1),6)]))
story.append(st); sp(8)

p("Models compared", H2)
p("For classification we compare <b>Logistic Regression</b> (a linear, highly interpretable "
  "baseline), a <b>Decision Tree</b> (non-linear, rule-based), and a <b>Random Forest</b> "
  "(an ensemble of bootstrapped trees that typically leads on accuracy). For regression we "
  "compare <b>Linear Regression</b>, a <b>Decision Tree Regressor</b>, and a <b>Random Forest "
  "Regressor</b>. All models are implemented from scratch in NumPy (see "
  "<font face='Courier'>mllib.py</font>) so the mathematics is fully transparent and the "
  "project carries no external ML dependencies.")

p("Evaluation metrics", H2)
p("Classification models are judged primarily on <b>ROC-AUC</b>, which measures ranking "
  "quality independently of the decision threshold and is robust to the class imbalance "
  "present in both default and churn data. Accuracy, precision, recall, and F1 are reported "
  "alongside it. Regression models are judged on <b>RMSE</b> (primary), with MAE, R², and "
  "MAPE for context. Every metric is computed on a held-out 20% test set that the models "
  "never see during training.")
story.append(PageBreak())

# ============================================================ CASE STUDY TEMPLATE
def case_classification(key, company, title, problem, business, var_rows,
                        preprocessing_extra, interpretation):
    m = metrics[key]
    p(title, H1); hr()
    p(f"<b>Task type:</b> Binary classification &nbsp;|&nbsp; <b>Target:</b> "
      f"<font face='Courier'>{m['target']}</font> &nbsp;|&nbsp; <b>Positive rate:</b> "
      f"{m['positive_rate']*100:.1f}% &nbsp;|&nbsp; <b>Samples:</b> {m['rows']:,} "
      f"({m['train_n']:,} train / {m['test_n']:,} test)", SMALL)
    sp(6)
    p("Business problem", H2); p(business)

    p("Data overview", H2)
    p(f"The dataset contains <b>{m['rows']:,} records</b> and <b>{m['cols']} predictor "
      f"variables</b> plus the binary target <font face='Courier'>{m['target']}</font>. "
      f"The class distribution is imbalanced ({m['positive_rate']*100:.1f}% positive), which "
      f"is realistic for this domain and shapes both the preprocessing and the choice of "
      f"evaluation metric. {problem}")

    p("Variable dictionary", H3)
    story.append(var_table(var_rows)); sp(8)

    p("Data preprocessing", H2)
    p(f"Preprocessing is the core of this portfolio and is applied identically in principle "
      f"across all three case studies. The raw file contained <b>{m['missing_before']:,} "
      f"missing cells</b>; after treatment there are <b>{m['missing_after']:,}</b>. The "
      f"concrete steps were:")
    pre = [
      ("Missing-value imputation", "Numeric fields (e.g. income, credit score) are imputed with the column <b>median</b>, which is robust to skew; categorical fields are imputed with the <b>mode</b>. Median/mode statistics are computed on the data and applied consistently."),
      ("Outlier treatment", "Numeric features are <b>winsorised</b> to the 1st–99th percentile to blunt data-entry errors (e.g. incomes inflated by a factor of eight were injected into the raw data to simulate this) without discarding rows."),
      ("Categorical encoding", "Nominal variables are <b>one-hot encoded</b> with the first level dropped to avoid the dummy-variable trap and multicollinearity."),
      ("Feature scaling", "Features are <b>standardised</b> (zero mean, unit variance) for the logistic-regression model, which is sensitive to scale; tree models use the raw scale since they are scale-invariant."),
      ("Train/test split", f"A <b>stratified 80/20 split</b> preserves the {m['positive_rate']*100:.1f}% positive rate in both partitions so evaluation is unbiased."),
    ]
    pre += preprocessing_extra
    pd_=[[Paragraph(f"<b>{a}</b>",CELL),Paragraph(b,CELL)] for a,b in pre]
    pt=Table(pd_,colWidths=[1.5*inch,5.0*inch])
    pt.setStyle(TableStyle([("ROWBACKGROUNDS",(0,0),(-1,-1),[colors.white,LIGHT]),
        ("GRID",(0,0),(-1,-1),0.4,colors.HexColor("#c7d2da")),("VALIGN",(0,0),(-1,-1),"TOP"),
        ("TOPPADDING",(0,0),(-1,-1),4),("BOTTOMPADDING",(0,0),(-1,-1),4),("LEFTPADDING",(0,0),(-1,-1),6)]))
    story.append(pt); sp(10)

    p("Exploratory data analysis", H2)
    figure(f"{FIG}/{key}_eda.png", cap="Figure: target balance, a key predictor's distribution by class, a boxplot, and the numeric correlation matrix.")
    story.append(PageBreak())

    p(f"{company} — Modeling & Results", H2)
    tbl, best = metrics_table_cls(m["metrics"])
    story.append(tbl); sp(4)
    p(f"The best model on ROC-AUC is the <b>{best}</b> ({[r for r in m['metrics'] if r['model']==best][0]['roc_auc']:.3f}). "
      "Note the low recall at the default 0.5 threshold: with an imbalanced target the models "
      "rank risk well (high AUC) but are conservative about predicting the positive class. In "
      "deployment the decision threshold would be tuned to the business cost of false negatives "
      "versus false positives — a standard follow-up that trades precision for recall.", SMALL)
    sp(8)
    figure(f"{FIG}/{key}_models.png", cap="Figure: model comparison (ROC-AUC and F1), ROC curves, confusion matrix for the best model, and Random-Forest feature importance.")
    p("Interpretation", H3); p(interpretation)
    story.append(PageBreak())

def case_regression(key, company, title, business, problem, var_rows, interpretation):
    m = metrics[key]
    p(title, H1); hr()
    p(f"<b>Task type:</b> Regression &nbsp;|&nbsp; <b>Target:</b> "
      f"<font face='Courier'>{m['target']}</font> &nbsp;|&nbsp; <b>Mean value:</b> "
      f"{m['target_mean']:,.0f} MW &nbsp;|&nbsp; <b>Samples:</b> {m['rows']:,} "
      f"({m['train_n']:,} train / {m['test_n']:,} test)", SMALL)
    sp(6)
    p("Business problem", H2); p(business)
    p("Data overview", H2)
    p(f"The dataset is a <b>daily time series</b> of {m['rows']:,} observations spanning four "
      f"years, with {m['cols']} predictors and a continuous target "
      f"(<font face='Courier'>{m['target']}</font>, mean {m['target_mean']:,.0f} MW). {problem}")
    p("Variable dictionary", H3)
    story.append(var_table(var_rows)); sp(8)

    p("Data preprocessing", H2)
    p(f"The raw file contained <b>{m['missing_before']:,} missing cells</b> (simulated sensor "
      f"gaps); after treatment there are <b>{m['missing_after']:,}</b>. Steps:")
    pre=[
      ("Missing-value imputation","Sensor gaps in temperature and humidity are imputed with the column <b>median</b>."),
      ("Lag feature","A <b>prior-day demand</b> feature is engineered to capture autocorrelation, the single most useful signal in short-term load forecasting."),
      ("Degree-day features","<b>Heating</b> and <b>cooling degree days</b> are derived from temperature about a 65°F base, encoding the well-known U-shaped relationship between temperature and electricity load."),
      ("Categorical encoding","The <b>season</b> label is one-hot encoded (first level dropped)."),
      ("Feature scaling","Predictors are standardised for the linear model; tree models use the raw scale."),
      ("Train/test split","A random 80/20 split holds out 20% of days for unbiased evaluation."),
    ]
    pd_=[[Paragraph(f"<b>{a}</b>",CELL),Paragraph(b,CELL)] for a,b in pre]
    pt=Table(pd_,colWidths=[1.5*inch,5.0*inch])
    pt.setStyle(TableStyle([("ROWBACKGROUNDS",(0,0),(-1,-1),[colors.white,LIGHT]),
        ("GRID",(0,0),(-1,-1),0.4,colors.HexColor("#c7d2da")),("VALIGN",(0,0),(-1,-1),"TOP"),
        ("TOPPADDING",(0,0),(-1,-1),4),("BOTTOMPADDING",(0,0),(-1,-1),4),("LEFTPADDING",(0,0),(-1,-1),6)]))
    story.append(pt); sp(10)
    p("Exploratory data analysis", H2)
    figure(f"{FIG}/{key}_eda.png", cap="Figure: demand distribution, the U-shaped demand–temperature relationship, the four-year demand time series, and numeric correlations.")
    story.append(PageBreak())
    p(f"{company} — Modeling & Results", H2)
    tbl,best=metrics_table_reg(m["metrics"]); story.append(tbl); sp(4)
    br=[r for r in m['metrics'] if r['model']==best][0]
    p(f"The best model on RMSE is the <b>{best}</b> (RMSE {br['RMSE']:.0f} MW, R² {br['R2']:.3f}, "
      f"MAPE {br['MAPE']:.1f}%) — i.e. average error of roughly {br['MAPE']:.1f}% of peak load, "
      "accurate enough to support day-ahead operational planning.", SMALL)
    sp(8)
    figure(f"{FIG}/{key}_models.png", cap="Figure: R² by model, predicted-vs-actual scatter, residual plot, and Random-Forest feature importance.")
    p("Interpretation", H3); p(interpretation)
    story.append(PageBreak())

# ------- Citizens Bank vars
cb_vars = [
 ("age","numeric","Applicant age in years."),
 ("annual_income","numeric","Gross annual income in USD (missingness + outliers injected)."),
 ("employment_years","numeric","Years at current employer."),
 ("home_ownership","categorical","RENT / MORTGAGE / OWN."),
 ("loan_amount","numeric","Requested principal in USD."),
 ("loan_term_months","numeric","Loan term (36 or 60 months)."),
 ("interest_rate","numeric","Assigned APR (%), risk-based."),
 ("debt_to_income","numeric","Monthly debt payments as % of income."),
 ("credit_score","numeric","FICO-style score (300–850)."),
 ("num_open_accounts","numeric","Count of open credit lines."),
 ("num_delinquencies_2yr","numeric","Delinquencies in the last 2 years."),
 ("loan_purpose","categorical","Stated purpose (debt consolidation, etc.)."),
 ("region","categorical","U.S. Census region."),
 ("default","target","1 = borrower defaulted, 0 = repaid."),
]
case_classification("citizens_bank","Citizens Bank",
 "2. Citizens Bank — Loan Default Prediction",
 "The target is highly imbalanced because most borrowers repay, so ROC-AUC is the primary metric.",
 "Citizens Bank wants to estimate the probability that a loan applicant will default, so it can "
 "price risk into the interest rate, set approval cut-offs, and size loss reserves. A well-ranked "
 "risk score lets the bank approve more good customers while containing charge-offs.",
 cb_vars,
 [("Leakage check","The <font face='Courier'>customer_id</font> identifier is dropped so the model cannot memorise individuals.")],
 "The Random Forest leads on ROC-AUC. The most influential drivers — interest rate, debt-to-income, "
 "and credit score — are exactly the factors a credit analyst would expect, which is a good sanity "
 "check that the model has learned genuine risk signal rather than noise. Delinquency history also "
 "contributes despite being rare, reflecting its strong predictive value.")

# ------- Eversource vars
ev_vars = [
 ("date","datetime","Calendar date (dropped after feature extraction)."),
 ("day_of_week","numeric","0 = Monday … 6 = Sunday."),
 ("month","numeric","Month 1–12."),
 ("season","categorical","Winter / Spring / Summer / Fall."),
 ("is_weekend","binary","1 if Saturday/Sunday."),
 ("is_holiday","binary","1 on major U.S. holidays."),
 ("temperature_avg_f","numeric","Daily average temperature (°F)."),
 ("temperature_max_f","numeric","Daily maximum temperature (°F)."),
 ("humidity_pct","numeric","Relative humidity (%) (sensor gaps injected)."),
 ("heating_degree_days","numeric","max(65 − avg temp, 0), heating demand proxy."),
 ("cooling_degree_days","numeric","max(avg temp − 65, 0), cooling demand proxy."),
 ("economic_index","numeric","Regional activity index (upward trend)."),
 ("prior_day_demand_mw","numeric","Engineered lag: previous day's peak demand."),
 ("peak_demand_mw","target","Daily system peak electricity demand (MW)."),
]
case_regression("eversource","Eversource",
 "3. Eversource — Peak Electricity Demand Forecasting",
 "Eversource must forecast next-day peak electricity demand to schedule generation, buy power in "
 "day-ahead markets, and maintain grid reliability. Under-forecasting risks shortfalls; "
 "over-forecasting wastes money on unneeded capacity.",
 "Demand shows the classic U-shape in temperature — high in cold winters (heating) and hot summers "
 "(cooling) — plus lower load on weekends and holidays.",
 ev_vars,
 "Linear Regression performs strongly here because, once heating and cooling degree days linearise "
 "the U-shaped temperature effect, the relationship is largely additive. Temperature-derived "
 "features and the prior-day lag dominate importance, consistent with utility load-forecasting "
 "practice. The residual plot shows no strong structure, indicating the model is well specified.")

# ------- Gateway vars
gw_vars = [
 ("age","numeric","Customer age in years."),
 ("tenure_months","numeric","Months as a customer."),
 ("contract_type","categorical","Month-to-month / One year / Two year."),
 ("payment_method","categorical","Electronic check, mailed check, bank transfer, credit card."),
 ("autopay","binary","1 if enrolled in automatic payments."),
 ("monthly_charges","numeric","Current monthly bill (USD)."),
 ("total_charges","numeric","Lifetime charges to date (missingness injected)."),
 ("num_support_tickets","numeric","Support tickets opened."),
 ("avg_monthly_usage_gb","numeric","Average monthly data usage (GB)."),
 ("has_premium_support","binary","1 if premium support subscriber."),
 ("num_services","numeric","Count of subscribed services (1–6)."),
 ("satisfaction_score","numeric","Survey score 1–10 (missingness injected)."),
 ("churn","target","1 = customer cancelled, 0 = retained."),
]
case_classification("gateway","Gateway",
 "4. Gateway — Customer Churn Prediction",
 "As with default, churn is the minority class, so ROC-AUC anchors model selection.",
 "Gateway, a subscription-services provider, wants to identify customers likely to cancel so "
 "retention teams can intervene with targeted offers before they leave. Since acquiring a new "
 "customer costs far more than retaining one, even modest lift in ranking at-risk customers pays off.",
 gw_vars,
 [("Leakage check","<font face='Courier'>customer_id</font> is dropped before modeling.")],
 "Logistic Regression edges out the ensembles on ROC-AUC, and its coefficients are easy to explain "
 "to a retention team. The dominant churn signals — month-to-month contracts, short tenure, low "
 "satisfaction, and high support-ticket counts — point directly to actionable interventions such as "
 "incentivising annual contracts and prioritising customers with recent support friction.")

# ============================================================ CONCLUSION
p("5. Cross-Case Comparison & Conclusion", H1); hr()
p("Across three very different industries, the same disciplined pipeline produced credible, "
  "well-behaved models. The table below summarises the winning model and its headline metric for "
  "each case.")
summ_rows=[
 ["Citizens Bank","Loan default (classification)", metrics["citizens_bank"]["best_model"],
  f'AUC {[r for r in metrics["citizens_bank"]["metrics"] if r["model"]==metrics["citizens_bank"]["best_model"]][0]["roc_auc"]:.3f}'],
 ["Eversource","Demand forecast (regression)", metrics["eversource"]["best_model"],
  f'R² {[r for r in metrics["eversource"]["metrics"] if r["model"]==metrics["eversource"]["best_model"]][0]["R2"]:.3f}'],
 ["Gateway","Customer churn (classification)", metrics["gateway"]["best_model"],
  f'AUC {[r for r in metrics["gateway"]["metrics"] if r["model"]==metrics["gateway"]["best_model"]][0]["roc_auc"]:.3f}'],
]
sd=[[Paragraph(h,CELLB) for h in ["Company","Problem","Best model","Headline metric"]]]
for r in summ_rows: sd.append([Paragraph(str(c),CELL) for c in r])
st=Table(sd,colWidths=[1.4*inch,2.4*inch,1.5*inch,1.2*inch],repeatRows=1)
st.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),NAVY),
    ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,LIGHT]),
    ("GRID",(0,0),(-1,-1),0.4,colors.HexColor("#c7d2da")),("VALIGN",(0,0),(-1,-1),"TOP"),
    ("TOPPADDING",(0,0),(-1,-1),4),("BOTTOMPADDING",(0,0),(-1,-1),4),("LEFTPADDING",(0,0),(-1,-1),6)]))
story.append(st); sp(10)
p("Key takeaways", H2)
p("<b>1. Preprocessing carries the project.</b> Consistent imputation, outlier winsorising, correct "
  "encoding, and leakage-safe splitting mattered more to reliability than the choice of algorithm. "
  "<b>2. Match the metric to the data.</b> Both classification problems are imbalanced, so ROC-AUC — "
  "not raw accuracy — drove model selection, and threshold tuning is the natural deployment step. "
  "<b>3. No single model wins everywhere.</b> Random Forest led on loan default, Linear Regression on "
  "demand (once degree-day features linearised the temperature effect), and Logistic Regression on "
  "churn — a reminder to always compare a linear baseline against non-linear ensembles. "
  "<b>4. Interpretable drivers build trust.</b> In every case the top features matched domain "
  "intuition, which is essential for adoption in regulated settings like banking and utilities.")
p("Limitations & next steps", H2)
p("The datasets are synthetic, so absolute metric values reflect the generative design rather than "
  "real-world performance; the value here is the methodology. Natural extensions include "
  "cross-validation and hyperparameter search, calibrated probabilities, class-imbalance handling "
  "(class weights or resampling) with tuned thresholds, gradient-boosted trees, and — for Eversource — "
  "proper time-series validation that respects chronological order.")
p("Reproducibility & files", H2)
p("Every result in this document is regenerated by running <font face='Courier'>generate_data.py</font> "
  "then <font face='Courier'>run_all.py</font> with fixed seeds. Accompanying files saved alongside this "
  "PDF include the raw and processed datasets (CSV), all figures (PNG), the metrics summary (JSON), and "
  "the full source code, including the from-scratch model library <font face='Courier'>mllib.py</font>.")

# ---- footer with page numbers
def footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#c7d2da")); canvas.setLineWidth(0.5)
    canvas.line(0.9*inch, 0.72*inch, 7.6*inch, 0.72*inch)
    canvas.setFont("Helvetica", 8); canvas.setFillColor(GREY)
    canvas.drawString(0.9*inch, 0.55*inch, "Machine Learning Portfolio — Three Industry Case Studies")
    canvas.drawRightString(7.6*inch, 0.55*inch, f"Page {doc.page}")
    canvas.restoreState()

doc = SimpleDocTemplate(OUT, pagesize=letter,
    leftMargin=0.9*inch, rightMargin=0.9*inch, topMargin=0.8*inch, bottomMargin=0.9*inch,
    title="Machine Learning Portfolio - Three Case Studies", author="NAVAK")
def first(canvas, doc):  # no footer on title page
    pass
doc.build(story, onFirstPage=first, onLaterPages=footer)
print("PDF written:", OUT)
