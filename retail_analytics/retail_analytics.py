"""
=============================================================================
 Retail Customer Behavior Analytics and Smart Segmentation
 for Targeted Marketing
=============================================================================

 End-to-end Python pipeline:
   1. Load & clean retail transaction data
   2. Exploratory Data Analysis (EDA)
   3. RFM (Recency, Frequency, Monetary) analysis & rule-based segments
   4. Cohort retention analysis
   5. K-Means clustering on RFM features
   6. Business recommendations per segment
   7. Visualizations (saved as PNG) + CSV exports

 Author : Student Mini-Project (Portfolio Ready)
 Dataset: data/online_retail.csv
          Expected columns (graceful fallbacks applied if missing):
            CustomerID, InvoiceNo, InvoiceDate, ProductCategory,
            Quantity, UnitPrice, Discount, Country

 -----------------------------------------------------------------------------
 How to Run This Project
 -----------------------------------------------------------------------------
   1. Install Python 3.9+
   2. Install requirements:
        pip install pandas numpy matplotlib seaborn scikit-learn
   3. Place your dataset at:  data/online_retail.csv
      (e.g. UCI "Online Retail" dataset from Kaggle)
   4. Run:
        python retail_analytics.py
   5. Outputs:
        outputs/  -> cleaned data, RFM table, clustered customers (CSV)
        charts/   -> all generated PNG visualisations
=============================================================================
"""

# ---------------------------------------------------------------------------
# 1. Imports
# ---------------------------------------------------------------------------
import os
import sys
import warnings
from datetime import timedelta

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["axes.titleweight"] = "bold"

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
DATA_PATH = r"C:\Users\senth\OneDrive\Desktop\retail_analytics\data\Online Retail.xlsx"
OUTPUT_DIR   = "outputs"
CHART_DIR    = "charts"
RANDOM_STATE = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CHART_DIR,  exist_ok=True)


# ---------------------------------------------------------------------------
# 2. Load dataset
# ---------------------------------------------------------------------------
def load_data(path: str) -> pd.DataFrame:
    """Load the retail CSV. Tries a couple of encodings for safety."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. "
            "Place your retail CSV there or update DATA_PATH."
        )
    for enc in ("utf-8", "latin-1", "ISO-8859-1"):
        try:
            df = pd.read_csv(path, encoding=enc)
            print(f"[OK] Loaded {len(df):,} rows  (encoding={enc})")
            return df
        except UnicodeDecodeError:
            continue
    raise RuntimeError("Could not decode CSV with common encodings.")


# ---------------------------------------------------------------------------
# 3. Data cleaning & preprocessing
# ---------------------------------------------------------------------------
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Standardise columns, drop bad rows, build TotalAmount."""
    df = df.copy()

    # ---- Column aliasing (graceful fallback) ----------------------------
    alias = {
        "Customer ID":     "CustomerID",
        "customer_id":     "CustomerID",
        "Invoice":         "InvoiceNo",
        "invoice_no":      "InvoiceNo",
        "Invoice Date":    "InvoiceDate",
        "invoice_date":    "InvoiceDate",
        "Price":           "UnitPrice",
        "unit_price":      "UnitPrice",
        "Description":     "ProductCategory",
        "Category":        "ProductCategory",
        "product_category":"ProductCategory",
    }
    df.rename(columns={k: v for k, v in alias.items() if k in df.columns},
              inplace=True)

    required = ["CustomerID", "InvoiceDate", "Quantity", "UnitPrice"]
    missing  = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Required columns missing from dataset: {missing}")

    # Optional columns — fill defaults if absent
    if "InvoiceNo"       not in df.columns: df["InvoiceNo"]       = np.arange(len(df))
    if "ProductCategory" not in df.columns: df["ProductCategory"] = "Unknown"
    if "Country"         not in df.columns: df["Country"]         = "Unknown"
    if "Discount"        not in df.columns: df["Discount"]        = 0.0

    # ---- Type coercion --------------------------------------------------
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df["Quantity"]    = pd.to_numeric(df["Quantity"],  errors="coerce")
    df["UnitPrice"]   = pd.to_numeric(df["UnitPrice"], errors="coerce")
    df["Discount"]    = pd.to_numeric(df["Discount"],  errors="coerce").fillna(0)

    # ---- Drop bad rows --------------------------------------------------
    before = len(df)
    df = df.dropna(subset=["CustomerID", "InvoiceDate", "Quantity", "UnitPrice"])
    df = df.drop_duplicates()
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
    df["CustomerID"] = df["CustomerID"].astype(str)

    # ---- Feature: TotalAmount ------------------------------------------
    df["TotalAmount"] = df["Quantity"] * df["UnitPrice"] * (1 - df["Discount"])

    print(f"[OK] Cleaned: {before:,} -> {len(df):,} rows "
          f"({before - len(df):,} removed)")
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# 4. Exploratory Data Analysis
# ---------------------------------------------------------------------------
def run_eda(df: pd.DataFrame) -> None:
    """Generate headline EDA stats + charts."""
    total_sales = df["TotalAmount"].sum()
    n_customers = df["CustomerID"].nunique()
    n_orders    = df["InvoiceNo"].nunique()

    print("\n--- EDA SUMMARY ---")
    print(f"Total sales        : {total_sales:,.2f}")
    print(f"Unique customers   : {n_customers:,}")
    print(f"Unique invoices    : {n_orders:,}")
    print(f"Date range         : {df['InvoiceDate'].min().date()} "
          f"to {df['InvoiceDate'].max().date()}")

    # ---- Monthly sales trend -------------------------------------------
    monthly = (df.set_index("InvoiceDate")
                 .resample("ME")["TotalAmount"].sum())

    plt.figure()
    monthly.plot(marker="o", color="#2E86AB")
    plt.title("Monthly Sales Trend")
    plt.ylabel("Revenue"); plt.xlabel("Month")
    plt.tight_layout()
    plt.savefig(f"{CHART_DIR}/monthly_sales.png", dpi=120)
    plt.close()

    # ---- Top product categories ----------------------------------------
    top_cat = (df.groupby("ProductCategory")["TotalAmount"]
                 .sum().sort_values(ascending=False).head(10))
    plt.figure()
    sns.barplot(x=top_cat.values, y=top_cat.index, palette="viridis")
    plt.title("Top 10 Product Categories by Revenue")
    plt.xlabel("Revenue"); plt.ylabel("")
    plt.tight_layout()
    plt.savefig(f"{CHART_DIR}/top_categories.png", dpi=120)
    plt.close()

    # ---- Top countries --------------------------------------------------
    top_country = (df.groupby("Country")["TotalAmount"]
                     .sum().sort_values(ascending=False).head(10))
    plt.figure()
    sns.barplot(x=top_country.values, y=top_country.index, palette="mako")
    plt.title("Top 10 Countries by Revenue")
    plt.xlabel("Revenue"); plt.ylabel("")
    plt.tight_layout()
    plt.savefig(f"{CHART_DIR}/top_countries.png", dpi=120)
    plt.close()

    # ---- Customer purchase frequency -----------------------------------
    freq = df.groupby("CustomerID")["InvoiceNo"].nunique()
    plt.figure()
    sns.histplot(freq.clip(upper=freq.quantile(0.99)),
                 bins=40, color="#A23B72")
    plt.title("Customer Purchase Frequency")
    plt.xlabel("Number of Invoices per Customer")
    plt.tight_layout()
    plt.savefig(f"{CHART_DIR}/purchase_frequency.png", dpi=120)
    plt.close()


# ---------------------------------------------------------------------------
# 5. RFM analysis
# ---------------------------------------------------------------------------
def compute_rfm(df: pd.DataFrame) -> pd.DataFrame:
    """Recency / Frequency / Monetary table per customer, + R/F/M scores."""
    snapshot = df["InvoiceDate"].max() + timedelta(days=1)

    rfm = df.groupby("CustomerID").agg(
        Recency  =("InvoiceDate", lambda x: (snapshot - x.max()).days),
        Frequency=("InvoiceNo",   "nunique"),
        Monetary =("TotalAmount", "sum"),
    ).reset_index()

    # Quartile scores (1 worst .. 4 best)
    rfm["R_Score"] = pd.qcut(rfm["Recency"],   4, labels=[4, 3, 2, 1]).astype(int)
    rfm["F_Score"] = pd.qcut(rfm["Frequency"].rank(method="first"),
                             4, labels=[1, 2, 3, 4]).astype(int)
    rfm["M_Score"] = pd.qcut(rfm["Monetary"],  4, labels=[1, 2, 3, 4]).astype(int)
    rfm["RFM_Score"] = rfm["R_Score"] + rfm["F_Score"] + rfm["M_Score"]

    # Rule-based segments
    def label(r):
        if r["RFM_Score"] >= 10:                        return "Champions"
        if r["R_Score"] >= 3 and r["F_Score"] >= 3:     return "Loyal"
        if r["R_Score"] >= 3 and r["F_Score"] <= 2:     return "Potential Loyalists"
        if r["R_Score"] <= 2 and r["F_Score"] >= 3:     return "At Risk"
        if r["R_Score"] == 1 and r["F_Score"] == 1:     return "Lost"
        return "Others"

    rfm["Segment"] = rfm.apply(label, axis=1)
    print(f"[OK] RFM built for {len(rfm):,} customers")
    return rfm


# ---------------------------------------------------------------------------
# 6. Cohort analysis
# ---------------------------------------------------------------------------
def cohort_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Monthly cohort retention matrix + heatmap."""
    d = df[["CustomerID", "InvoiceDate", "InvoiceNo"]].copy()
    d["InvoiceMonth"] = d["InvoiceDate"].dt.to_period("M").dt.to_timestamp()
    d["CohortMonth"]  = d.groupby("CustomerID")["InvoiceDate"] \
                         .transform("min").dt.to_period("M").dt.to_timestamp()

    diff = (d["InvoiceMonth"].dt.year  - d["CohortMonth"].dt.year) * 12 + \
           (d["InvoiceMonth"].dt.month - d["CohortMonth"].dt.month)
    d["CohortIndex"] = diff + 1

    counts = (d.groupby(["CohortMonth", "CohortIndex"])["CustomerID"]
                .nunique().reset_index())
    matrix = counts.pivot(index="CohortMonth",
                          columns="CohortIndex",
                          values="CustomerID")
    retention = matrix.divide(matrix.iloc[:, 0], axis=0) * 100

    plt.figure(figsize=(12, 7))
    sns.heatmap(retention.round(1), annot=True, fmt=".1f",
                cmap="YlGnBu", cbar_kws={"label": "Retention %"})
    plt.title("Cohort Retention Heatmap (%)")
    plt.xlabel("Months Since First Purchase")
    plt.ylabel("Cohort Month")
    plt.tight_layout()
    plt.savefig(f"{CHART_DIR}/cohort_retention.png", dpi=120)
    plt.close()
    print("[OK] Cohort retention heatmap saved")
    return retention


# ---------------------------------------------------------------------------
# 7. K-Means clustering on RFM
# ---------------------------------------------------------------------------
def kmeans_segmentation(rfm: pd.DataFrame, k_range=range(2, 9)) -> pd.DataFrame:
    """Log-transform + standardize RFM, pick k via elbow, fit final model."""
    feats = rfm[["Recency", "Frequency", "Monetary"]].copy()
    feats_log = np.log1p(feats)                       # tame skew
    scaler  = StandardScaler()
    X       = scaler.fit_transform(feats_log)

    # ---- Elbow method --------------------------------------------------
    inertias = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        km.fit(X)
        inertias.append(km.inertia_)

    plt.figure()
    plt.plot(list(k_range), inertias, marker="o", color="#E63946")
    plt.title("Elbow Method – Optimal K")
    plt.xlabel("Number of Clusters (k)"); plt.ylabel("Inertia")
    plt.tight_layout()
    plt.savefig(f"{CHART_DIR}/elbow.png", dpi=120)
    plt.close()

    # Heuristic elbow: largest second-derivative drop
    diffs = np.diff(inertias, 2)
    optimal_k = list(k_range)[int(np.argmax(diffs)) + 1] if len(diffs) else 4
    optimal_k = max(3, min(optimal_k, 6))
    print(f"[OK] Chosen K = {optimal_k}")

    final = KMeans(n_clusters=optimal_k, n_init=10, random_state=RANDOM_STATE)
    rfm = rfm.copy()
    rfm["Cluster"] = final.fit_predict(X)

    summary = rfm.groupby("Cluster").agg(
        Customers =("CustomerID", "count"),
        AvgRecency=("Recency",   "mean"),
        AvgFreq   =("Frequency", "mean"),
        AvgSpend  =("Monetary",  "mean"),
    ).round(2)
    print("\n--- CLUSTER SUMMARY ---")
    print(summary)

    # Cluster comparison chart
    summary[["AvgRecency", "AvgFreq", "AvgSpend"]].plot(
        kind="bar", figsize=(10, 6), colormap="Set2")
    plt.title("Cluster Comparison (RFM Means)")
    plt.ylabel("Value"); plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(f"{CHART_DIR}/cluster_comparison.png", dpi=120)
    plt.close()

    return rfm


# ---------------------------------------------------------------------------
# 8. Business recommendations
# ---------------------------------------------------------------------------
RECOMMENDATIONS = {
    "Champions":           "Reward with loyalty perks & early access to new products.",
    "Loyal":               "Upsell premium products and request referrals/reviews.",
    "Potential Loyalists": "Engage with personalised offers to build habit.",
    "At Risk":             "Send win-back discounts and re-engagement emails.",
    "Lost":                "Run reactivation campaign or final clearance offer.",
    "Others":              "Nurture with general newsletters and seasonal promos.",
}

def add_recommendations(rfm: pd.DataFrame) -> pd.DataFrame:
    rfm = rfm.copy()
    rfm["Recommendation"] = rfm["Segment"].map(RECOMMENDATIONS)
    return rfm


def plot_segments(rfm: pd.DataFrame) -> None:
    counts = rfm["Segment"].value_counts()
    plt.figure()
    sns.barplot(x=counts.values, y=counts.index, palette="rocket")
    plt.title("Customer Segments (Rule-Based)")
    plt.xlabel("Number of Customers")
    plt.tight_layout()
    plt.savefig(f"{CHART_DIR}/segments.png", dpi=120)
    plt.close()


# ---------------------------------------------------------------------------
# 9. Pipeline
# ---------------------------------------------------------------------------
def main():
    print("=" * 65)
    print(" Retail Customer Behavior Analytics & Smart Segmentation")
    print("=" * 65)

    df_raw   = load_data(DATA_PATH)
    df_clean = clean_data(df_raw)
    df_clean.to_csv(f"{OUTPUT_DIR}/cleaned_data.csv", index=False)

    run_eda(df_clean)

    rfm = compute_rfm(df_clean)
    rfm.to_csv(f"{OUTPUT_DIR}/rfm_table.csv", index=False)
    plot_segments(rfm)

    cohort_analysis(df_clean)

    rfm_clustered = kmeans_segmentation(rfm)
    rfm_clustered = add_recommendations(rfm_clustered)
    rfm_clustered.to_csv(f"{OUTPUT_DIR}/clustered_customers.csv", index=False)

    # ---- Final printed insights ----------------------------------------
    print("\n" + "=" * 65)
    print(" FINAL BUSINESS INSIGHTS")
    print("=" * 65)
    seg_summary = (rfm_clustered.groupby("Segment")
                   .agg(Customers=("CustomerID", "count"),
                        AvgSpend =("Monetary",  "mean"))
                   .sort_values("Customers", ascending=False)
                   .round(2))
    print(seg_summary)
    print("\nRecommendations per segment:")
    for seg, rec in RECOMMENDATIONS.items():
        print(f"  • {seg:<20s} -> {rec}")

    print(f"\n[OK] All CSVs saved to '{OUTPUT_DIR}/'")
    print(f"[OK] All charts saved to '{CHART_DIR}/'")
    print("Done.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n[ERROR] Pipeline failed: {e}")
        sys.exit(1)
