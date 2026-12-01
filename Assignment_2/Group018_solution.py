# %% [markdown]
# # FIT5196 Assessment 2 - Data Cleansing, Audit and Transformation
# 
# **Group:** Group018
# 
# | Member | Student ID | Notebook sections |
# |---|---|---|
# | Vinish Sivasankaran | [redacted] | Configuration & Environment, Integration, Testing/Review, submission |
# | Arham Chowdary | [redacted] | foundation, EDA, prices, seasonal models |
# | Pritam Vijaykar | [redacted] | 1.1 Dirty data, 1.4 export of dirty CSV |
# | Bright Koilraj | [redacted] | 1.2 Missing data, 1.3 Outliers, 1.4 export of missing and outlier CSVs |
# | Himanshu Vinchurkar | [redacted] | 2 Audit and validation, 3 Customer profiling |
# 
# **How to run.** Extract `Group018_A2.zip` into `Group018_A2/` beside this notebook, keep `Group018_helpers.py` beside it, install `requirements.txt`, then Restart and Run All. The run is offline and writes only the three cleaned CSVs and `audit_log.csv` to the notebook folder; inputs are never modified.
# 
# **Evidence IDs.** Each check carries a short ID (for example `EDA-03`, `PRICE-03`, `MODEL-01`, `RULE-01`) that the audit log's `evidence` column cites, so every logged change traces back to a section here.
# 

# %% [markdown]
# ## 0. Configuration and environment

# %%
# ---------------------------------------------------------------
# 0. Configuration - the ONLY cell a marker needs to edit
# ---------------------------------------------------------------
from pathlib import Path

GROUP_ID = "Group018"
DATA_DIR = Path(f"{GROUP_ID}_A2")   # extracted A2 package, beside this notebook
OUTPUT_DIR = Path(".")              # cleaned CSVs and audit log are written here
RANDOM_STATE = 42                   # every split in the notebook uses this seed

# Inputs (read only - never overwritten)
DIRTY_INPUT = DATA_DIR / f"{GROUP_ID}_dirty_data.csv"
MISSING_INPUT = DATA_DIR / f"{GROUP_ID}_missing_data.csv"
OUTLIER_INPUT = DATA_DIR / f"{GROUP_ID}_outlier_data.csv"
WAREHOUSES_INPUT = DATA_DIR / "warehouses.csv"
INPUT_MANIFEST = DATA_DIR / "input_manifest.csv"
A2_MANIFEST = DATA_DIR / "A2_manifest.json"
RESOURCE_CONTRACT = DATA_DIR / "resource_contract.json"
NLTK_DATA_DIR = DATA_DIR / "resources" / "nltk_data"

# Required outputs
DIRTY_OUTPUT = OUTPUT_DIR / f"{GROUP_ID}_dirty_clean.csv"
MISSING_OUTPUT = OUTPUT_DIR / f"{GROUP_ID}_missing_clean.csv"
OUTLIER_OUTPUT = OUTPUT_DIR / f"{GROUP_ID}_outlier_clean.csv"
AUDIT_OUTPUT = OUTPUT_DIR / "audit_log.csv"

INPUT_PATHS = {"dirty": DIRTY_INPUT, "missing": MISSING_INPUT, "outlier": OUTLIER_INPUT}

for p in [*INPUT_PATHS.values(), WAREHOUSES_INPUT, INPUT_MANIFEST, A2_MANIFEST, RESOURCE_CONTRACT]:
    assert p.exists(), f"Missing input: {p} - check DATA_DIR"
print("Group:", GROUP_ID)
print("Input directory (relative):", DATA_DIR.as_posix())
print("Output directory (relative):", OUTPUT_DIR.as_posix())


# %% [markdown]
# All configurable paths, the group ID and the random seed live in this one cell. Paths are relative, so a marker only changes `DATA_DIR` or `OUTPUT_DIR` if their layout differs; no cleaning logic depends on a personal or Drive path. The assertion stops the run early if the package is not where the notebook expects it.

# %% [markdown]
# ### 0.1 Dependencies and local resources
# 
# Shared rules are defined once in `Group018_helpers.py` and imported as `h`, so the dirty, missing, outlier and validation sections apply exactly the same calculations. The module is part of the submission. `requirements.txt` pins the versions printed below.

# %%
# ---------------------------------------------------------------
# 0.1 Dependencies (versions printed for the record)
# ---------------------------------------------------------------
import sys, json, hashlib, platform
from importlib.metadata import version

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import sklearn
import nltk
from IPython.display import display

import Group018_helpers as h   # shared rules used by every section

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 30)

DEPENDENCIES = ["numpy", "pandas", "matplotlib", "scikit-learn", "nltk", "ipython"]
print("Python:", platform.python_version())
display(pd.DataFrame({"package": DEPENDENCIES,
                      "version": [version(p) for p in DEPENDENCIES]}))


# %% [markdown]
# The table records the environment of the submitted run. Only standard scientific packages are used: pandas and NumPy for wrangling, scikit-learn for the seasonal regressions and the reproducible split (`random_state=42`), matplotlib for figures and NLTK for VADER.

# %% [markdown]
# ### 0.2 Frozen VADER resource (evidence `ENV-01`)
# 
# Before any sentiment scoring, the supplied lexicon is verified against `resource_contract.json` and NLTK is restricted to the package-local copy.

# %%
# ---------------------------------------------------------------
# 0.2 Frozen VADER resource - verify before any sentiment scoring
# ---------------------------------------------------------------
vader, vader_info = h.load_vader(DATA_DIR, RESOURCE_CONTRACT)
VADER_THRESHOLD = vader_info["threshold"]

display(pd.Series(vader_info, name="value").to_frame())
print("NLTK search path restricted to:", [Path(p).name for p in nltk.data.path])


# %% [markdown]
# **Frozen VADER resource (evidence `ENV-01`).** `h.load_vader` stops the run unless three things hold: the installed NLTK is 3.9.2 as `resource_contract.json` requires, the SHA-256 of the supplied `vader_lexicon.zip` equals the contracted checksum, and NLTK resolves the lexicon inside `Group018_A2/resources/nltk_data` (its search path is restricted to that folder, so a separately downloaded lexicon cannot be used). All three passed. The contracted threshold, 0.05, is read from the contract rather than typed in.

# %% [markdown]
# ## Task 1 - Data cleansing and explanation (15 marks)
# 
# ### 1.0 Initial investigation and shared evidence
# 
# This section establishes, before any repair, what each batch contains, which values are reliable enough to calculate or fit with, and the shared evidence later sections reuse: the current unit prices (1.0.5), the VADER check (1.0.6), the seasonal delivery models (1.0.7) and a rule-by-rule consistency table (1.0.8).

# %% [markdown]
# #### 1.0.1 Structure, keys and manifests (evidence `EDA-01`)

# %%
# ---------------------------------------------------------------
# 1.0.1 Load batches and confirm they match the supplied manifests
# ---------------------------------------------------------------
batches = h.load_batches(INPUT_PATHS)               # all values kept as original strings
source_file = {k: Path(p).name for k, p in INPUT_PATHS.items()}
warehouses_df = pd.read_csv(WAREHOUSES_INPUT)
input_manifest = pd.read_csv(INPUT_MANIFEST)
with open(A2_MANIFEST, encoding="utf-8") as fh:
    a2_manifest = {f["path"]: f for f in json.load(fh)["files"]}

structure = []
for name, df in batches.items():
    fname = source_file[name]
    man = input_manifest.set_index("file_name").loc[fname]
    structure.append({
        "batch": name, "file": fname,
        "rows": len(df), "manifest_rows": int(man["rows"]),
        "columns": df.shape[1], "manifest_columns": int(man["columns"]),
        "schema_matches_spec": list(df.columns) == h.OUTPUT_COLUMNS,
        "sha256_matches_A2_manifest": h.sha256_file(INPUT_PATHS[name]) == a2_manifest[fname]["sha256"],
        "distinct_order_ids": df["order_id"].nunique(),
        "distinct_customers": df["customer_id"].nunique(),
        "blank_cells": int((df == "").sum().sum()),
    })
structure_df = pd.DataFrame(structure)
display(structure_df)

all_ids = pd.concat([df["order_id"] for df in batches.values()])
print("Order IDs across the three batches:", len(all_ids), "| distinct:", all_ids.nunique(),
      "| duplicated across batches:", int(all_ids.duplicated().sum()))
print("Order-ID pattern check (CORD + 6 digits):",
      bool(all_ids.str.fullmatch(r"CORD\d{6}").all()),
      "| customer-ID pattern (CUS + 5 digits):",
      bool(pd.concat([d["customer_id"] for d in batches.values()]).str.fullmatch(r"CUS\d{5}").all()))
print("\nWarehouse reference (treated as correct):")
display(warehouses_df)


# %% [markdown]
# **Interpretation.** All three batches match `input_manifest.csv` (500 rows, 16 columns each) and the SHA-256 checksums in `A2_manifest.json`, so we are working on the unaltered allocated package. Every file has the specified 16-column schema in the specified order. Order IDs are unique within each batch and across all three (1,500 distinct), and every ID follows the `CORD` + 6 digits and `CUS` + 5 digits patterns, so `order_id` is safe as the matching key for repairs, removals and the audit log. Customers repeat (317, 312 and 318 distinct per batch), which matters for Task 3 aggregation.
# 
# Values are read with `dtype=str` and `keep_default_na=False`, so original representations (dates, booleans, `0` vs `0.00`) and genuine empty fields are preserved for diagnosis. Batch identity is kept by the `batches` dictionary keys and `source_file`, not by an extra column, so the frames keep the exact output schema.

# %% [markdown]
# #### 1.0.2 Missingness (evidence `EDA-02`)

# %%
# ---------------------------------------------------------------
# 1.0.2 Missingness by field and by row
# ---------------------------------------------------------------
blank_by_field = pd.DataFrame({name: (df == "").sum() for name, df in batches.items()})
display(blank_by_field[blank_by_field.sum(axis=1) > 0])

blanks_per_row = (batches["missing"] == "").sum(axis=1)
print("Missing batch - blanks per row:")
display(blanks_per_row.value_counts().rename_axis("blank_fields_in_row").to_frame("rows"))

guaranteed = ["order_id", "customer_id", "shopping_cart", "customer_long",
              "coupon_discount", "latest_customer_review"]
print("Blanks in fields the spec guarantees complete:",
      int(sum((df[guaranteed] == "").sum().sum() for df in batches.values())))


# %% [markdown]
# **Interpretation.** Blanks occur only in the missing batch: 81 cells over eight fields (`nearest_warehouse` 11, the other seven 10 each). Every affected row has exactly one blank and 419 rows are complete, so each missing value can be recovered from the row's other, guaranteed-correct fields without chained imputation. The six fields the spec guarantees complete in all batches have no blanks. Because every missing field is defined by a published relationship (cart prices, formula, calendar, haversine, VADER or the seasonal model), Section 1.2 can avoid blanket mean, median or mode imputation entirely.

# %% [markdown]
# #### 1.0.3 Categories, booleans and dates (evidence `EDA-03`)

# %%
# ---------------------------------------------------------------
# 1.0.3 Categories, boolean representations and date formats
# ---------------------------------------------------------------
cat_cols = ["nearest_warehouse", "season", "is_expedited_delivery", "is_happy_customer"]
for col in cat_cols:
    counts = pd.DataFrame({n: df[col].replace("", "<blank>").value_counts() for n, df in batches.items()})
    print(f"\n{col}")
    display(counts.fillna(0).astype(int))

date_formats = pd.DataFrame({n: df["date"].map(h.date_format_label).value_counts()
                             for n, df in batches.items()}).fillna(0).astype(int)
print("\nDate formats as written")
display(date_formats)

failures = []
for n, df in batches.items():
    for oid, raw in zip(df["order_id"], df["date"]):
        try:
            h.parse_order_date(raw)
        except ValueError:
            failures.append((n, oid, raw))
parsed_dates = pd.concat([df["date"].map(h.parse_order_date) for df in batches.values()])
print("Dates that fail the published date rule:", len(failures), "of", len(parsed_dates))
print("Parsed date range:", parsed_dates.min(), "to", parsed_dates.max())
print("\nExamples of non-ISO dates and their standardised form:")
display(pd.DataFrame([(n, oid, raw, h.parse_order_date(raw))
                      for n, df in batches.items()
                      for oid, raw in zip(df["order_id"], df["date"])
                      if h.date_format_label(raw) != "YYYY-MM-DD"],
                     columns=["batch", "order_id", "raw_date", "standardised"]).head(10))


# %% [markdown]
# **Interpretation.**
# - **Warehouse names:** the missing and outlier batches use only the three reference names. The dirty batch also contains `Baker's`, `Nickolsen` and `THOMPSON WH` (3 rows each), which are not valid reference names and are flagged for 1.1.
# - **Seasons and booleans:** only the four season names and `True`/`False` appear, so categorical values are well formed. Whether a season or flag is *correct* is tested against its rule in 1.0.6 to 1.0.8.
# - **Dates:** the missing and outlier batches are entirely `YYYY-MM-DD`. The dirty batch has 8 non-ISO dates (3 day-first slash, 3 year-first slash, 2 month-name). All 1,500 dates parse under the published rule (slash dates are day-first unless they start with a four-digit year), and every parsed date falls within 2019.

# %% [markdown]
# #### 1.0.4 Numeric distributions and locations (evidence `EDA-04`)

# %%
# ---------------------------------------------------------------
# 1.0.4 Numeric distributions and customer locations
# ---------------------------------------------------------------
num_cols = ["order_price", "delivery_charges", "coupon_discount", "order_total",
            "distance_to_nearest_warehouse", "customer_lat", "customer_long"]
numeric = {n: df[num_cols].replace("", np.nan).astype(float) for n, df in batches.items()}
summary = pd.concat({n: d.describe().T[["count", "mean", "min", "50%", "max"]]
                     for n, d in numeric.items()}, names=["batch", "field"])
display(summary.round(4))

print("Coupon values used:", sorted(pd.concat([d["coupon_discount"] for d in numeric.values()]).unique()))
cart_sizes = pd.concat({n: df["shopping_cart"].map(lambda c: sum(i["quantity"] for i in h.parse_cart(c)))
                        for n, df in batches.items()})
print("Units per cart: min", cart_sizes.min(), "| median", cart_sizes.median(), "| max", cart_sizes.max())

fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=False)
for ax, (name, d) in zip(axes, numeric.items()):
    ok = d["customer_lat"] < 0
    ax.scatter(d.loc[ok, "customer_long"], d.loc[ok, "customer_lat"], s=8, alpha=0.5, label="customers")
    if (~ok).any():
        ax.scatter(d.loc[~ok, "customer_long"], -d.loc[~ok, "customer_lat"], s=40, marker="x",
                   color="crimson", label=f"lat > 0 (plotted at -lat), n={int((~ok).sum())}")
    ax.scatter(warehouses_df["longitude"], warehouses_df["latitude"], s=120, marker="*",
               color="black", label="warehouses")
    ax.set_title(f"{name} batch")
    ax.xaxis.set_major_locator(plt.MaxNLocator(5))
    ax.set_xlabel("customer_long"); ax.set_ylabel("customer_lat")
    ax.legend(fontsize=8, loc="lower left")
fig.suptitle("Figure 1 - Customer locations against the three Melbourne warehouses")
plt.tight_layout(); plt.show()

print("Rows with customer_lat > 0:", {n: int((d["customer_lat"] > 0).sum()) for n, d in numeric.items()})


# %% [markdown]
# **Interpretation.** Monetary fields are positive and on consistent scales across batches; coupons take only 0, 5, 10, 15, 20 or 25 percent, and carts hold 1 to 10 units. Large order prices are explained by multi-unit carts of expensive products, so magnitude alone is not evidence of an error. The outlier batch's maximum charge (44.98) is higher than the other batches', but Section 1.3 judges charges by residual, not by size.
# 
# Figure 1 shows customers in all batches clustered around the three warehouses. The dirty batch has 8 customers with **positive** latitude (about +37.8), which would place them in the northern hemisphere. Plotted at their negated latitude (red crosses), they fall among the other Melbourne customers, consistent with a sign error in `customer_lat`; `customer_long` is guaranteed correct. Customers in the missing and outlier batches all lie within the Melbourne area, so their coordinates can support haversine calculations.

# %% [markdown]
# #### 1.0.5 Current unit prices (evidence `PRICE-01` to `PRICE-04`)
# 
# Each order gives one linear equation, where the left-hand side sums each product's cart quantity times its unknown current price and the right-hand side is the order's `order_price`. Stacking the equations gives a quantity matrix X with one column per product, and the price vector p is the least-squares solution of X p = order_price.

# %%
# ---------------------------------------------------------------
# 1.0.5 Current unit prices from cart / order_price equations
# ---------------------------------------------------------------
from sklearn.model_selection import train_test_split

PRODUCTS = h.cart_products(batches.values())
print("Distinct products across the three batches:", len(PRODUCTS))

price_source = batches["outlier"]            # order_price guaranteed valid here
UNIT_PRICES, price_diag = h.infer_prices(price_source, PRODUCTS)

# (a) Repeat the inference on an 80% split and test on the unseen 20%
tr_idx, te_idx = train_test_split(np.arange(len(price_source)), test_size=0.2,
                                  random_state=RANDOM_STATE)
split_prices, split_diag = h.infer_prices(price_source.iloc[tr_idx], PRODUCTS)

def price_agreement(df, prices):
    calc = df["shopping_cart"].map(lambda c: h.calculate_order_price(c, prices))
    err = (calc - df["order_price"].astype(float)).abs()
    return len(df), int((err <= 0.01 + 1e-9).sum()), float(err.max())

missing_with_price = batches["missing"][batches["missing"]["order_price"] != ""]
evidence_rows = [
    ("PRICE-01 fit equations (outlier batch, all rows)", *price_agreement(price_source, UNIT_PRICES)),
    ("PRICE-02 80% split -> unseen 20% of outlier batch", *price_agreement(price_source.iloc[te_idx], split_prices)),
    ("PRICE-03 independent batch: missing rows with order_price", *price_agreement(missing_with_price, UNIT_PRICES)),
    ("PRICE-04 dirty batch (diagnostic only, not used to fit)", *price_agreement(batches["dirty"], UNIT_PRICES)),
]
price_evidence = pd.DataFrame(evidence_rows, columns=["check", "rows", "within_AUD_0.01", "max_abs_error"])
price_evidence["match_rate"] = (price_evidence["within_AUD_0.01"] / price_evidence["rows"]).map("{:.1%}".format)
display(price_evidence)

usage = pd.Series(h.quantity_matrix(price_source, PRODUCTS).astype(bool).sum(axis=0), index=PRODUCTS)
price_table = pd.DataFrame({
    "current_unit_price_AUD": UNIT_PRICES,
    "raw_least_squares": price_diag["raw_prices"],
    "price_from_80pct_split": split_prices,
    "orders_containing_product": usage,
})
display(price_table)
print(f"Equations {price_diag['equations']} | unknowns {price_diag['unknowns']} | rank {price_diag['rank']}")
print(f"Largest gap between a raw estimate and whole cents: {price_diag['max_distance_from_whole_cents']:.2e}")
print("80% split reproduces identical prices:", split_prices == UNIT_PRICES)


# %% [markdown]
# **Evidence selection.** Prices are fitted on the outlier batch only: the spec guarantees its `order_price` and `shopping_cart` are correct (only `delivery_charges` is anomalous), and it has no blanks. The dirty batch is excluded from fitting because any of its prices might be the corrupted field.
# 
# **Results.** The 500 equations have rank 12, equal to the number of products, so every price is identifiable. Every product appears in at least 60 orders. The unrounded least-squares estimates sit within 5e-12 of whole cents, so rounding to cents changes nothing material. The inferred prices were checked three ways:
# - **`PRICE-01`:** they reproduce all 500 fitting equations using the published rounding (item amounts rounded, then the sum).
# - **`PRICE-02`:** refitting on an 80% split (`random_state=42`) gives identical prices, which reproduce all 100 unseen orders.
# - **`PRICE-03`:** on a different batch, all 490 observed `order_price` values in the missing batch match within AUD 0.01.
# 
# **Diagnostic (`PRICE-04`).** Exactly 8 dirty-batch orders disagree with their carts. These are candidates for a corrupted `order_price` (or a total that depends on it) and are examined in 1.1. A1 catalogue prices were not used.

# %% [markdown]
# #### 1.0.6 Review happiness under the published VADER rule (evidence `VADER-01`)
# 
# `latest_customer_review` is scored exactly as supplied: no translation, cleaning or rewriting. `is_happy_customer` is True when compound >= 0.05; the sentinel `No review submitted` counts as happy and is not treated as missing.

# %%
# ---------------------------------------------------------------
# 1.0.6 VADER rule applied to the supplied reviews
# ---------------------------------------------------------------
vader_rows = []
compounds = {}
for name, df in batches.items():
    comp = df["latest_customer_review"].map(lambda t: h.vader_compound(t, vader))
    compounds[name] = comp
    rule = df["latest_customer_review"].map(lambda t: h.vader_happy(t, vader, VADER_THRESHOLD))
    observed = df["is_happy_customer"]
    known = observed != ""
    vader_rows.append({
        "batch": name,
        "reviews": len(df),
        "sentinel_no_review": int((df["latest_customer_review"] == h.NO_REVIEW_SENTINEL).sum()),
        "rule_happy": int(rule.sum()),
        "observed_flag_present": int(known.sum()),
        "agree_with_rule": int((observed[known].map(h.boolean_to_int) == rule[known].astype(int)).sum()),
        "disagree_with_rule": int((observed[known].map(h.boolean_to_int) != rule[known].astype(int)).sum()),
        "scores_near_threshold_(|c-0.05|<0.01)": int(((comp.dropna() - VADER_THRESHOLD).abs() < 0.01).sum()),
    })
display(pd.DataFrame(vader_rows))

fig, ax = plt.subplots(figsize=(8, 3.4))
ax.hist([c.dropna() for c in compounds.values()], bins=40, label=list(compounds), stacked=True)
ax.axvline(VADER_THRESHOLD, color="black", ls="--", lw=1, label="threshold 0.05")
ax.set_xlabel("VADER compound score"); ax.set_ylabel("reviews")
ax.set_title("Figure 2 - Compound scores of supplied reviews (sentinel excluded)")
ax.legend(fontsize=8); plt.tight_layout(); plt.show()


# %% [markdown]
# **Interpretation.** The rule reproduces every observed flag in the outlier batch (500/500) and every present flag in the missing batch (490/490). This independently confirms that the frozen lexicon, the threshold and the sentinel handling match how the data were generated, and that the rule can safely fill the 10 missing flags. No compound score lies within 0.01 of the threshold (Figure 2), so the classification is not sensitive to floating-point detail. In the dirty batch, 8 stored flags disagree with the rule; they are examined in 1.1, where the rule result is the independent evidence.

# %% [markdown]
# #### 1.0.7 Seasonal delivery-charge models (evidence `MODEL-01`)
# 
# For each season s, delivery_charges = b0 + b1 x distance_to_nearest_warehouse + b2 x is_expedited_delivery + b3 x is_happy_customer, with both booleans encoded 1 = True, 0 = False.

# %%
# ---------------------------------------------------------------
# 1.0.7 Seasonal delivery-charge models
# ---------------------------------------------------------------
MODEL_FIELDS = ["season", "distance_to_nearest_warehouse", "is_expedited_delivery",
                "is_happy_customer", "delivery_charges"]
missing_batch = batches["missing"]
model_train = missing_batch[(missing_batch[MODEL_FIELDS] != "").all(axis=1)]
print(f"Training source: missing batch rows complete in all model fields = "
      f"{len(model_train)} of {len(missing_batch)}")

SEASONAL_MODELS, model_results, heldout_resid = h.fit_seasonal_models(
    model_train, test_size=0.2, random_state=RANDOM_STATE)

display(model_results.set_index("season").round({
    "heldout_R2": 6, "heldout_MAE": 4, "heldout_max_abs_resid": 4, "intercept": 4,
    "coef_distance": 4, "coef_expedited": 4, "coef_happy": 4, "full_max_abs_resid": 4}))

assert (model_results["heldout_R2"] >= 0.99).all(), "Investigate: a season has held-out R2 < 0.99"

# Example of the prediction helper later sections use
ex = model_train.iloc[0]
print("predict_delivery example:", ex["order_id"], ex["season"],
      "observed", ex["delivery_charges"], "expected",
      round(h.predict_delivery(SEASONAL_MODELS, ex["season"], ex["distance_to_nearest_warehouse"],
                               ex["is_expedited_delivery"], ex["is_happy_customer"]), 4))

fig, axes = plt.subplots(1, 4, figsize=(15, 3.4), sharey=True)
for ax, season in zip(axes, h.SEASONS):
    part = heldout_resid[heldout_resid["season"] == season]
    ax.scatter(part["predicted"], part["residual"], s=14)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_title(f"{season} (n_test={len(part)})")
    ax.set_xlabel("predicted charge (AUD)")
axes[0].set_ylabel("held-out residual (AUD)")
fig.suptitle("Figure 3 - Held-out residuals per season: all within a cent of rounding noise")
plt.tight_layout(); plt.show()


# %% [markdown]
# **Training and evaluation selection.** The models are trained on missing-batch rows that are complete in the five model fields: 450 of 500. The spec guarantees that every *observed* value in that batch is correct, so these rows are clean without relying on any of our own repairs. The outlier batch is excluded because its charges contain the anomalies being detected, and the dirty batch because any field may be corrupted.
# 
# Within each season, a reproducible 80/20 split (`random_state=42`) gives the held-out evaluation. The final model used downstream is then refitted on all clean rows of that season.
# 
# **Results.**
# - **Held-out fit:** R² is at least 0.999999 in every season, MAE is 0.0024 to 0.0029, and the largest held-out absolute residual is 0.0064, comfortably inside the 0.08 marking tolerance.
# - **Residuals (Figure 3):** randomly scattered around zero with no trend across the predicted range, consistent with cent-level rounding of the observed charges rather than a missing predictor.
# - **Coefficients:** they settle on round values, for example Summer about 10 + 0.70 x distance + 10 x expedited - 2 x happy, and Winter about 14 + 0.85 x distance + 13 x expedited - 4 x happy. Seasons differ in every coefficient, which supports separate seasonal models rather than one pooled model.
# 
# A high R² alone does not prove later repairs are correct, so each repaired row is also re-checked against every rule in Task 2.
# 
# `h.predict_delivery` returns a season's expected charge for later use. Missing charges use it only when the order-total relationship cannot recover them, and 1.3 uses it for residuals.

# %% [markdown]
# #### 1.0.8 Business-rule consistency per batch (evidence `RULE-01`)
# 
# Every published rule is evaluated on every row using that row's own values. A rule is *not evaluable* when a needed input is blank. The delivery check uses a screening tolerance of AUD 0.05, more than nine times the largest clean residual in 1.0.7. It is a diagnostic only; the outlier decision rule is chosen and justified in 1.3.

# %%
# ---------------------------------------------------------------
# 1.0.8 Business-rule consistency in every batch
# ---------------------------------------------------------------
DELIVERY_TOL = 0.05   # >9x the largest clean residual (1.0.7); a screening threshold, not the 1.3 outlier rule

rule_results = {name: h.rule_checks(df, warehouses_df, UNIT_PRICES, vader, SEASONAL_MODELS,
                                    threshold=VADER_THRESHOLD, delivery_tol=DELIVERY_TOL)
                for name, df in batches.items()}
rule_table = h.rule_summary(rule_results)
failed = rule_table.pivot(index="rule", columns="batch", values="failed").loc[list(h.RULE_DESCRIPTIONS)]
not_eval = rule_table.pivot(index="rule", columns="batch", values="not_evaluable").loc[list(h.RULE_DESCRIPTIONS)]
rule_overview = pd.concat({"failed": failed, "not_evaluable": not_eval}, axis=1)
rule_overview.insert(0, "rule", [h.RULE_DESCRIPTIONS[r] for r in rule_overview.index])
display(rule_overview)

# Rows failing at least one rule, and the pattern of failures in the dirty batch
for name, checks in rule_results.items():
    print(f"{name}: rows failing >=1 rule = {int((checks == False).any(axis=1).sum())}")

def failure_pattern(row):
    fails = [rule for rule, value in row.items() if not pd.isna(value) and not bool(value)]
    return " + ".join(fails) if fails else "(passes all)"

dirty_patterns = rule_results["dirty"].apply(failure_pattern, axis=1)
print("\nDirty batch - failure patterns (input for 1.1):")
display(dirty_patterns.value_counts().rename_axis("failed_rules").to_frame("rows"))

out_resid = h.delivery_residuals(batches["outlier"], SEASONAL_MODELS)
out_fail = rule_results["outlier"]
print("Outlier batch: rows failing the delivery check also failing the total formula:",
      int((out_fail["delivery_matches_model"] == False).sum()), "->",
      int(((out_fail["delivery_matches_model"] == False) & (out_fail["total_matches_formula"] == False)).sum()))

out_expected = batches["outlier"]["delivery_charges"].astype(float) - out_resid
flag = out_resid.abs() > DELIVERY_TOL
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.scatter(out_expected[~flag], out_resid[~flag], s=10, label=f"|residual| <= {DELIVERY_TOL} (n={int((~flag).sum())})")
ax.scatter(out_expected[flag], out_resid[flag], s=22, color="crimson", label=f"|residual| > {DELIVERY_TOL} (n={int(flag.sum())})")
ax.axhline(0, color="black", lw=0.8)
ax.set_xlabel("expected charge from seasonal model (AUD)"); ax.set_ylabel("observed - expected (AUD)")
ax.set_title("Figure 4 - Outlier batch residuals preview (decision rule is set in 1.3)")
ax.legend(fontsize=8)
plt.tight_layout(); plt.show()


# %% [markdown]
# **Interpretation.**
# - **Missing batch:** passes every rule wherever the inputs are present (0 failures). This supports the batch guarantee that observed values are correct, and validates the helper functions on independent data.
# - **Outlier batch:** 25 rows fail, and only on the delivery-model check and, for the same 25 rows, the total formula. Nothing else fails: dates, seasons, locations, prices and happiness are all consistent. This is the signature the spec describes, an anomalous `delivery_charges` with all other fields intact.
#   - Because each order total still reflects the original charge, the formula failure gives independent support (separate from the regression) for treating these charges as anomalous.
#   - Figure 4 shows the flagged residuals range from about 6 to 22, while all other rows sit at zero. The large residuals occur across the full range of expected charges, so the flagged rows are not simply the most expensive deliveries.
# - **Dirty batch:** 81 rows fail at least one rule; 419 pass every rule and need no change. The failures fall into a small number of distinct patterns.
#   - Several checks can fail because of **one** corrupted field: a wrong `customer_lat` breaks the location, warehouse and distance checks together, and a wrong `season` breaks both the calendar check and the delivery model.
#   - Section 1.1 therefore reads each pattern, uses the batch guarantees (at most one bad field per row; `customer_long`, cart, coupon and review always correct) to identify the single responsible field, and repairs only that field. The pattern table above is its starting evidence.
# 
# **Observations reliable for calculation or fitting:** all outlier-batch fields except `delivery_charges` (used for prices); all observed missing-batch values (used for the seasonal models); and dirty-batch rows only after 1.1 shows they pass every rule.

# %% [markdown]
# #### 1.0.9 Shared objects and confidence levels (evidence `AUDIT-DEF`)

# %%
# ---------------------------------------------------------------
# 1.0.9 Shared objects handed to Sections 1.1-3
# ---------------------------------------------------------------
recorder = h.ChangeRecorder()   # every repair/removal in 1.1-1.3 is logged here as it happens

display(pd.DataFrame({"level": list(h.CONFIDENCE_LEVELS),
                      "definition": list(h.CONFIDENCE_LEVELS.values())}))

handoff = pd.DataFrame([
    ("batches", "dict of raw string DataFrames (never modified in place)", "1.0.1"),
    ("source_file", "batch name -> exact input filename for the audit log", "1.0.1"),
    ("warehouses_df", "reference warehouses", "1.0.1"),
    ("vader / VADER_THRESHOLD", "verified frozen analyser and 0.05 threshold", "0.2"),
    ("UNIT_PRICES", "12 inferred current unit prices", "1.0.5"),
    ("SEASONAL_MODELS", "fitted per-season LinearRegression models", "1.0.7"),
    ("rule_results", "per-row True/False/NA for every rule, per batch", "1.0.8"),
    ("recorder", "ChangeRecorder -> audit_log.csv in Task 2", "1.0.9"),
], columns=["object", "content", "evidence"])
display(handoff)


# %% [markdown]
# `recorder` is created once here and every later section logs changes into it the moment a value is changed (`recorder.log(...)` for a field, `recorder.log_removal(...)` for an outlier row). Task 2 then exports it unchanged as `audit_log.csv`, so the log describes what the code actually did.
# 
# The recorder enforces the spec's conventions: `<MISSING>` replaces an empty original value, removed outliers use field `delivery_charges` with corrected value `ROW_REMOVED`, `issue_type` must be `dirty`, `missing` or `outlier_row`, and `confidence` must be one of the three levels defined above. Inputs in `batches` are never modified; each later section works on its own copy.

# %% [markdown]
# ### 1.1 Dirty data - diagnose and repair
# 
# The spec gives two guarantees for this batch: each row has **at most one** wrong field, and `order_id`, `customer_id`, `shopping_cart`, `customer_long`, `coupon_discount` and `latest_customer_review` are always correct. Section 1.0.8 found 81 rows that fail at least one rule and 419 that pass all twelve. Those 419 rows are left exactly as supplied.
# 
# The difficulty is that one bad field can make several checks fail together. A wrong `customer_lat`, for example, breaks the Melbourne, nearest-warehouse and distance checks at once, and a wrong `season` breaks both the calendar check and the delivery model. Reading a failure pattern by eye could easily blame the wrong field. So instead of hard-coding "pattern X means field Y", each failing row is put through a **single-field test**: for every field that is allowed to be wrong, replace only that field with the value its published rule implies from the rest of the row, then re-run all twelve rules. The responsible field is the one, and only one, whose correction makes the whole row pass. This uses the at-most-one-error guarantee directly and turns "which check do we believe?" into a test the code can verify.

# %% [markdown]
# #### 1.1.1 Which field is wrong? Single-field test on every failing row (evidence `DIRTY-01`)
# 
# `propose()` gives the rule-implied value of a field using only the row's *other* fields: the date rule, the calendar season, the haversine warehouse and distance, the cart price, the total formula (forwards for `order_total`, rearranged for `delivery_charges`), and the VADER rule. Two fields have no formula of their own, so their only possible correction is the opposite value: `customer_lat` is negated (the 1.0.4 map showed positive latitudes are a sign error), and `is_expedited_delivery` is flipped. A candidate is skipped when the rule already agrees with the stored value, because that field cannot be the culprit.

# %%
# ---------------------------------------------------------------
# 1.1.1 Single-field diagnosis of every failing dirty row
# ---------------------------------------------------------------
dirty_raw = batches["dirty"]                    # untouched input (strings)
dirty_clean = dirty_raw.copy()                  # working copy; only diagnosed cells change
DIRTY_SRC = source_file["dirty"]
dirty_checks = rule_results["dirty"]            # 1.0.8 rule results on the raw batch

# Spec guarantees: these are always correct in the dirty batch, so they are never candidates
GUARANTEED = ["order_id", "customer_id", "shopping_cart", "customer_long",
              "coupon_discount", "latest_customer_review"]

fmt_num = h.fmt_num        # shared formatter (helpers): 2 dp money, 4 dp km, no trailing zeros

def model_residual(r, expedited):
    """Observed delivery charge minus the seasonal-model charge for a given expedited flag."""
    return float(r["delivery_charges"]) - h.predict_delivery(
        SEASONAL_MODELS, r["season"], r["distance_to_nearest_warehouse"], expedited, r["is_happy_customer"])

def propose(field, r):
    """Value the published rule implies for `field`, computed from the row's OTHER fields."""
    if field == "date":
        return h.parse_order_date(r["date"])                       # same day, ISO representation
    if field == "season":
        return h.month_to_season(r["date"])
    if field == "customer_lat":                                    # sign error: negate, keep digits
        text = r["customer_lat"].strip()
        return text[1:] if text.startswith("-") else "-" + text.lstrip("+")
    if field == "nearest_warehouse":
        return h.nearest_warehouse(r["customer_lat"], r["customer_long"], warehouses_df)[0]
    if field == "distance_to_nearest_warehouse":
        return fmt_num(h.nearest_warehouse(r["customer_lat"], r["customer_long"], warehouses_df)[1], 4)
    if field == "order_price":
        return fmt_num(h.calculate_order_price(r["shopping_cart"], UNIT_PRICES), 2)
    if field == "order_total":
        return fmt_num(h.calculate_order_total(r["order_price"], r["coupon_discount"], r["delivery_charges"]), 2)
    if field == "delivery_charges":
        return fmt_num(h.delivery_from_total(r["order_total"], r["order_price"], r["coupon_discount"]), 2)
    if field == "is_happy_customer":
        return h.bool_to_text(h.vader_happy(r["latest_customer_review"], vader, VADER_THRESHOLD))
    if field == "is_expedited_delivery":
        return h.bool_to_text(not h.boolean_to_int(r["is_expedited_delivery"]))
    raise KeyError(field)

CANDIDATE_FIELDS = ["date", "season", "customer_lat", "nearest_warehouse",
                    "distance_to_nearest_warehouse", "order_price", "order_total",
                    "delivery_charges", "is_happy_customer", "is_expedited_delivery"]
assert not set(CANDIDATE_FIELDS) & set(GUARANTEED)

# Every failing row: try replacing ONE candidate field with its rule-implied value,
# then re-run all 12 rules on that trial row. A field is "responsible" if fixing it alone
# makes the whole row pass.
fail_idx = dirty_checks.index[(dirty_checks == False).any(axis=1)]
trials, trial_meta = [], []
for idx in fail_idx:
    r = dirty_raw.loc[idx]
    for field in CANDIDATE_FIELDS:
        new = propose(field, r)
        if new == r[field]:
            continue                                               # rule agrees already: not a suspect
        trial = r.copy(); trial[field] = new
        trials.append(trial); trial_meta.append((idx, field, new))
trial_df = pd.DataFrame(trials).reset_index(drop=True)
trial_rules = h.rule_checks(trial_df, warehouses_df, UNIT_PRICES, vader, SEASONAL_MODELS,
                            threshold=VADER_THRESHOLD, delivery_tol=DELIVERY_TOL)
trial_pass = (trial_rules == True).all(axis=1).to_numpy()

diag = pd.DataFrame(trial_meta, columns=["row", "field", "proposed"])
diag["repairs_all_rules"] = trial_pass
winners = diag[diag["repairs_all_rules"]]
n_winners = winners.groupby("row").size().reindex(fail_idx, fill_value=0)

diagnosis = pd.DataFrame({
    "order_id": dirty_raw.loc[fail_idx, "order_id"],
    "failed_rules": dirty_checks.loc[fail_idx].apply(failure_pattern, axis=1),
    "fields_tested": diag.groupby("row").size().reindex(fail_idx, fill_value=0),
    "fields_that_repair_row": n_winners,
})
diagnosis["responsible_field"] = winners.set_index("row")["field"].reindex(fail_idx)
diagnosis["proposed_value"] = winners.set_index("row")["proposed"].reindex(fail_idx)

print(f"Rows failing >= 1 rule: {len(fail_idx)} | single-field trials run: {len(diag)}")
print("Rows with exactly one repairing field:", int((n_winners == 1).sum()),
      "| none:", int((n_winners == 0).sum()), "| more than one:", int((n_winners > 1).sum()))

pattern_summary = (diagnosis.groupby(["failed_rules", "responsible_field"]).size()
                   .rename("rows").reset_index().sort_values("rows", ascending=False))
display(pattern_summary.reset_index(drop=True))

# How disagreeing checks were resolved: every field the failures could point to, and the one that works
diag["failed_rules"] = diagnosis.loc[diag["row"], "failed_rules"].to_numpy()
resolution = diag.groupby("failed_rules").agg(
    rows=("row", "nunique"),
    fields_tested=("field", lambda s: ", ".join(sorted(set(s)))),
    field_that_repairs=("field", lambda s: ", ".join(sorted(set(s[diag.loc[s.index, "repairs_all_rules"]])))),
).sort_values("rows", ascending=False)
with pd.option_context("display.max_colwidth", 120):
    display(resolution)
assert (n_winners == 1).all(), "A failing row has no unique single-field repair - investigate before changing it"

# %% [markdown]
# **Interpretation.** Every one of the 81 failing rows has exactly one field whose correction makes all twelve rules pass; no row has zero or two. The assertion stops the run otherwise, so nothing is changed on a guess. The second table shows how checks that disagree are resolved:
# 
# | Failure pattern | Responsible field | Why the other explanations are rejected |
# |---|---|---|
# | warehouse name not in reference + not nearest | `nearest_warehouse` | The stored distance and coordinates agree with each other and with the haversine nearest warehouse; only the label is wrong (`Baker's`, `Nickolsen`, `THOMPSON WH`). |
# | Melbourne + distance (+ nearest) | `customer_lat` | Flipping the latitude sign alone restores Melbourne, nearest warehouse and distance. Recomputing distance or warehouse from the wrong latitude would still leave the customer outside Melbourne. |
# | distance + delivery model | `distance_to_nearest_warehouse` | Coordinates and warehouse agree, so the distance is wrong; the model fails only because it was fed that distance. |
# | season + delivery model | `season` | The date gives the calendar season; the model then fits with the corrected season. |
# | happy + delivery model | `is_happy_customer` | VADER on the unchanged review decides the flag; the model check passes once the flag is right. |
# | delivery model only | `is_expedited_delivery` | Total formula passes, so the charge is consistent with price and total; season, distance and happy all pass their own rules. The expedited flag is the only model input left. |
# | total + delivery model | `delivery_charges` | Price matches the cart and the model rejects the charge; recovering it from the total fixes both checks. Recomputing the total instead would leave the model failure. |
# | total formula only | `order_total` | Price matches the cart and the charge matches the model, so the total is the odd one out. |
# | cart price + total | `order_price` | The cart is guaranteed correct, so the cart-based price is right; the total then agrees again. |
# | date not ISO | `date` | Same day re-written under the published rule; every other rule already passes. |
# 
# `customer_lat` and `is_expedited_delivery` appear in every "fields tested" list because their flipped value always differs from the stored one; they are tested and rejected wherever they are not the cause.

# %% [markdown]
# #### 1.1.2 Apply the repair and log it (evidence `DIRTY-02`)
# 
# Each diagnosed value is written into the working copy and into `recorder` in the same step, so the audit log only describes changes the code actually made. Values follow the input file's representation (money 2 dp, distance 4 dp, no trailing zeros, booleans `True`/`False`, dates `YYYY-MM-DD`). The `evidence` column records the failed rules, the single-field result and a row-level cross-check that does not rely on the rule used to repair the value.

# %%
# ---------------------------------------------------------------
# 1.1.2 Apply the diagnosed repair and log it (evidence DIRTY-02)
# ---------------------------------------------------------------
DIRTY_METHOD = {
    "date": "re-written as YYYY-MM-DD under the published date rule (slash dates day-first unless year-first)",
    "season": "Australian season of the calendar month of date",
    "customer_lat": "sign corrected (latitude negated, digits kept); customer_long guaranteed correct",
    "nearest_warehouse": "warehouse with minimum haversine distance (R = 6371 km)",
    "distance_to_nearest_warehouse": "minimum haversine distance (R = 6371 km), 4 dp",
    "order_price": "sum(round(qty x inferred unit price, 2)) over cart, rounded to 2 dp",
    "order_total": "round(order_price x (1 - coupon/100) + delivery_charges, 2)",
    "delivery_charges": "round(order_total - order_price x (1 - coupon/100), 2)",
    "is_happy_customer": "VADER compound >= 0.05 on review as supplied; sentinel = True",
    "is_expedited_delivery": "flag flipped; seasonal model reproduces observed charge only with the new value",
}
DIRTY_CONF = {f: "high" for f in DIRTY_METHOD}
DIRTY_CONF["is_expedited_delivery"] = "medium"     # only repair that rests on the fitted model (AUDIT-DEF)

def cross_check(field, r_old, r_new):
    """Independent, row-level evidence written into the audit log's evidence column."""
    if field == "order_price":
        alt = h.price_from_total(r_new["order_total"], r_new["delivery_charges"], r_new["coupon_discount"])
        return f"total-implied price {alt:.2f}"
    if field == "customer_lat":
        name, dist = h.nearest_warehouse(r_new["customer_lat"], r_new["customer_long"], warehouses_df)
        return (f"stored distance {r_new['distance_to_nearest_warehouse']} reproduced ({dist:.4f} km to {name}); "
                f"stored warehouse {r_new['nearest_warehouse']} is nearest")
    if field in ("delivery_charges", "season", "distance_to_nearest_warehouse"):
        return f"|charge - seasonal model| now {abs(model_residual(r_new, r_new['is_expedited_delivery'])):.4f}"
    if field == "order_total":
        return f"charge vs model diff {abs(model_residual(r_new, r_new['is_expedited_delivery'])):.4f}"
    if field == "is_happy_customer":
        comp = h.vader_compound(r_new["latest_customer_review"], vader)
        return "sentinel 'No review submitted'" if comp is None else f"compound {comp:.4f}"
    if field == "is_expedited_delivery":
        return (f"|resid| old flag {abs(model_residual(r_old, r_old['is_expedited_delivery'])):.4f}, "
                f"new flag {abs(model_residual(r_new, r_new['is_expedited_delivery'])):.4f}")
    if field == "nearest_warehouse":
        return f"observed distance {r_new['distance_to_nearest_warehouse']} belongs to {r_new['nearest_warehouse']}"
    if field == "date":
        return f"parsed {r_new['date']}; stored season {r_new['season']} = calendar season {h.month_to_season(r_new['date'])}"
    return ""

repairs = []
for idx, row in diagnosis.iterrows():
    field, value = row["responsible_field"], row["proposed_value"]
    r_old = dirty_raw.loc[idx]
    dirty_clean.at[idx, field] = value
    note = cross_check(field, r_old, dirty_clean.loc[idx])
    recorder.log(DIRTY_SRC, r_old["order_id"], field, "dirty", r_old[field], value,
                 DIRTY_METHOD[field],
                 f"1.1 DIRTY-01 failed [{row['failed_rules']}]; only single-field fix passing all 12 rules; "
                 f"row check: {note}",
                 DIRTY_CONF[field])
    repairs.append({"order_id": r_old["order_id"], "field": field,
                    "original": r_old[field], "corrected": value, "cross_check": note})

repair_table = pd.DataFrame(repairs)
print("Cells repaired:", len(repair_table), "| audit records so far:", len(recorder))
display(repair_table["field"].value_counts().rename_axis("field").to_frame("cells_repaired"))
with pd.option_context("display.max_rows", 100, "display.max_colwidth", 70):
    display(repair_table.sort_values(["field", "order_id"]).reset_index(drop=True))

# %% [markdown]
# **Reading the cross-checks.**
# - **`order_price`:** the cart-based price is compared with the price implied by the stored total, charge and coupon. Two different calculations agree: exactly for six orders and within AUD 0.01 for CORD000312 and CORD000418, where the stored total was itself rounded to the cent. This also confirms the total, charge and coupon of these rows are fine.
# - **`delivery_charges`:** the value comes from the exact total formula, not from the model; the model is only the independent check, and the repaired charge agrees with the model well inside the 0.05 screening tolerance (`MODEL-01`, `RULE-01`).
# - **`season`, `distance_to_nearest_warehouse`:** after the repair, the untouched stored charge agrees with the seasonal model, which it did not before.
# - **`customer_lat`:** with the sign restored, the haversine distance equals the *stored* distance to 4 dp and the stored warehouse is the nearest. Two fields that were never changed independently confirm the corrected coordinate.
# - **`is_happy_customer`:** the VADER compound is shown; none is close to the 0.05 threshold.
# - **Confidence:** every repair is `high` (a published deterministic rule, or an unambiguous representation fix) except `is_expedited_delivery`, which is `medium` because the flag is chosen through the fitted model (`AUDIT-DEF`).

# %% [markdown]
# #### 1.1.3 Checks on the repaired batch (evidence `DIRTY-03`)

# %%
# ---------------------------------------------------------------
# 1.1.3 Checks on the repaired batch (evidence DIRTY-03)
# ---------------------------------------------------------------
# (a) margin behind the only model-based repair: expedited flag
exp_fix = diagnosis[diagnosis["responsible_field"] == "is_expedited_delivery"].index
exp_margin = pd.DataFrame({
    "order_id": dirty_raw.loc[exp_fix, "order_id"].to_numpy(),
    "season": dirty_raw.loc[exp_fix, "season"].to_numpy(),
    "original_flag": dirty_raw.loc[exp_fix, "is_expedited_delivery"].to_numpy(),
    "abs_resid_original": [abs(model_residual(dirty_raw.loc[i], dirty_raw.at[i, "is_expedited_delivery"])) for i in exp_fix],
    "abs_resid_corrected": [abs(model_residual(dirty_clean.loc[i], dirty_clean.at[i, "is_expedited_delivery"])) for i in exp_fix],
})
print("Expedited-flag repairs: residual with the original vs corrected flag (AUD)")
display(exp_margin.round(4))

# (b) name variants: haversine answer vs a simple spelling normalisation
wh_fix = diagnosis[diagnosis["responsible_field"] == "nearest_warehouse"].index
import difflib
norm = lambda s: "".join(ch for ch in s.lower() if ch.isalpha())
canon_by_norm = {norm(w): w for w in warehouses_df["warehouse"]}
def closest_name(raw):
    match = difflib.get_close_matches(norm(raw), list(canon_by_norm), n=1, cutoff=0.6)
    return canon_by_norm[match[0]] if match else None
spell_map = {v: closest_name(v) for v in sorted(set(dirty_raw.loc[wh_fix, "nearest_warehouse"]))}
wh_agree = all(spell_map[dirty_raw.at[i, "nearest_warehouse"]] == dirty_clean.at[i, "nearest_warehouse"] for i in wh_fix)
display(pd.DataFrame({"raw_name": list(spell_map), "spelling_suggests": list(spell_map.values())}))

# (c) structural, preservation and rule checks
changed = (dirty_clean != dirty_raw)
post_dirty = h.rule_checks(dirty_clean, warehouses_df, UNIT_PRICES, vader, SEASONAL_MODELS,
                           threshold=VADER_THRESHOLD, delivery_tol=DELIVERY_TOL)
repaired_mask = pd.Series(False, index=dirty_raw.index); repaired_mask[fail_idx] = True
before_after = pd.DataFrame({
    "rule": [h.RULE_DESCRIPTIONS[r] for r in h.RULE_DESCRIPTIONS],
    "failed_before": [int((dirty_checks[r] == False).sum()) for r in h.RULE_DESCRIPTIONS],
    "failed_after": [int((post_dirty[r] == False).sum()) for r in h.RULE_DESCRIPTIONS],
    "passed_after": [int((post_dirty[r] == True).sum()) for r in h.RULE_DESCRIPTIONS],
}, index=list(h.RULE_DESCRIPTIONS))
print("Rule results on the dirty batch before and after repair")
display(before_after)
dirty_audit = recorder.to_frame()[recorder.to_frame()["source_file"] == DIRTY_SRC]
dirty_check_rows = [
    ("DIRTY-03a rows / distinct IDs / same ID order",
     f"{len(dirty_clean)} / {dirty_clean['order_id'].nunique()} / {(dirty_clean['order_id'] == dirty_raw['order_id']).all()}",
     len(dirty_clean) == 500 and dirty_clean["order_id"].nunique() == 500
     and bool((dirty_clean["order_id"] == dirty_raw["order_id"]).all())),
    ("DIRTY-03b cells changed / rows changed",
     f"{int(changed.sum().sum())} / {int(changed.any(axis=1).sum())}",
     int(changed.sum().sum()) == len(fail_idx) and int(changed.any(axis=1).sum()) == len(fail_idx)),
    ("DIRTY-03c at most one changed cell per row", int(changed.sum(axis=1).max()),
     int(changed.sum(axis=1).max()) <= 1),
    ("DIRTY-03d rows passing all rules in raw data left untouched",
     int(changed[~repaired_mask].sum().sum()), int(changed[~repaired_mask].sum().sum()) == 0),
    ("DIRTY-03e guaranteed-correct fields changed", int(changed[GUARANTEED].sum().sum()),
     int(changed[GUARANTEED].sum().sum()) == 0),
    ("DIRTY-03f audit records for this batch = changed cells", len(dirty_audit),
     len(dirty_audit) == int(changed.sum().sum())),
    ("DIRTY-03g rule failures after repair (all 12 rules)", int((post_dirty == False).sum().sum()),
     int((post_dirty == False).sum().sum()) == 0),
    ("DIRTY-03h rule checks not evaluable after repair", int(post_dirty.isna().sum().sum()),
     int(post_dirty.isna().sum().sum()) == 0),
    ("DIRTY-03i warehouse fixes agree with spelling normalisation", wh_agree, wh_agree),
    ("DIRTY-03j max |residual| with corrected expedited flag (AUD)",
     round(exp_margin["abs_resid_corrected"].max(), 4) if len(exp_margin) else "n/a",
     (exp_margin["abs_resid_corrected"].max() <= DELIVERY_TOL) if len(exp_margin) else True),
    ("DIRTY-03k min |residual| with original expedited flag (AUD)",
     round(exp_margin["abs_resid_original"].min(), 4) if len(exp_margin) else "n/a",
     (exp_margin["abs_resid_original"].min() > 100 * exp_margin["abs_resid_corrected"].max()) if len(exp_margin) else True),
]
dirty_checks_table = pd.DataFrame(dirty_check_rows, columns=["check", "observed", "pass"])
display(dirty_checks_table)
assert dirty_checks_table["pass"].all(), "A dirty-batch check failed - investigate before export"

# %% [markdown]
# **What the checks tell us.**
# - **Expedited flag.** With the original flag the model misses the stored charge by roughly the season's expedited surcharge; with the corrected flag it reproduces the charge at rounding-level error (`DIRTY-03j`, `DIRTY-03k`). Model error is far smaller than that gap, so it could not have flipped the decision. This is the only model-based repair, hence `medium` confidence.
# - **Warehouse names.** The haversine answer and a simple spelling comparison point to the same reference name for every variant, so the label fix does not depend on one method alone.
# - **Structure and preservation.** All 500 order IDs are kept in their original order. Exactly 81 cells changed, one per failing row; the 419 rows that already passed are untouched, and none of the guaranteed-correct fields changed. There is one audit record per changed cell.
# - **Business rules.** The before/after table shows each rule's failures in the raw dirty batch (the same counts as `RULE-01`) dropping to zero. Every row now passes all 12 rules and none is left unevaluable.
# 
# Passing every rule shows the repaired rows are internally consistent; it cannot catch an error that no published rule can see (for example a wrong `customer_id`). The spec does not allow such fields to be corrupted, and Task 2 repeats these checks after reading the exported CSV back from disk.

# %% [markdown]
# #### 1.1.4 Why not fix every failing check directly? (evidence `DIRTY-04`)
# 
# The spec warns against repeatedly modifying other fields to force agreement with a bad value. The naive alternative to the single-field test does exactly that: whenever a check fails, it recomputes the field that check produces, for example overwriting `order_total` whenever the total check fails, or replacing the charge with the model estimate whenever the delivery check fails. The comparison below is diagnostic only; nothing from it is written to the output.

# %%
# ---------------------------------------------------------------
# 1.1.4 Naive "repair every failed check" approach (diagnostic only, evidence DIRTY-04)
# ---------------------------------------------------------------
NAIVE_TARGET = {   # field a naive cleaner would overwrite when this check fails
    "date_iso_format": "date", "season_matches_date": "season",
    "warehouse_valid_name": "nearest_warehouse", "warehouse_is_nearest": "nearest_warehouse",
    "coords_in_melbourne": "customer_lat", "distance_matches": "distance_to_nearest_warehouse",
    "price_matches_cart": "order_price", "total_matches_formula": "order_total",
    "happy_matches_vader": "is_happy_customer", "delivery_matches_model": "delivery_charges",
}
naive = dirty_raw.copy()
for idx in fail_idx:
    r = dirty_raw.loc[idx]
    for rule, target in NAIVE_TARGET.items():
        if dirty_checks.at[idx, rule] == False:
            if target == "delivery_charges":      # naive: overwrite the charge with the model estimate
                naive.at[idx, target] = fmt_num(h.predict_delivery(
                    SEASONAL_MODELS, r["season"], r["distance_to_nearest_warehouse"],
                    r["is_expedited_delivery"], r["is_happy_customer"]), 2)
            else:
                naive.at[idx, target] = propose(target, r)

dirty_changed = (dirty_clean != dirty_raw)
naive_changed = (naive != dirty_raw)
naive_post = h.rule_checks(naive, warehouses_df, UNIT_PRICES, vader, SEASONAL_MODELS,
                           threshold=VADER_THRESHOLD, delivery_tol=DELIVERY_TOL)
naive_compare = pd.DataFrame([
    ("cells changed", int(naive_changed.sum().sum()), int(dirty_changed.sum().sum())),
    ("rows with more than one field changed", int((naive_changed.sum(axis=1) > 1).sum()),
     int((dirty_changed.sum(axis=1) > 1).sum())),
    ("valid cells overwritten", int((naive_changed & ~dirty_changed).sum().sum()), 0),
    ("corrupted cells left in place", int((dirty_changed & ~naive_changed).sum().sum()), 0),
    ("rows still failing a check afterwards", int((naive_post == False).any(axis=1).sum()),
     int((post_dirty == False).any(axis=1).sum())),
], columns=["measure", "naive: fix each failed check", "single-field test (used)"])
display(naive_compare)
left_in_place = (dirty_changed & ~naive_changed).sum()
print("Corrupted cells the naive approach leaves in place, by field:",
      left_in_place[left_in_place > 0].to_dict())


# %% [markdown]
# **Interpretation.** Recomputing the output of every failed check would change 132 cells instead of 81:
# - it would change more than one field in 48 rows, which the batch guarantee says cannot be right;
# - it would overwrite 59 valid cells, for example correct totals rewritten to agree with a wrong price, and correct charges replaced by model estimates (which the spec warns against);
# - it would leave all 8 wrong expedited flags in place, changing the charge instead;
# - 56 rows would still fail at least one check.
# 
# The single-field test changes only the 81 cells that are actually wrong, one per failing row, and every row then passes all 12 checks. This is the practical difference between reading a failure pattern and testing which single field explains it.

# %% [markdown]
# ### 1.2 Missing data - recover omitted values
# 
# The spec tells us this batch has omissions only: every value that *is* present is correct, and 1.0.8 found no rule failures here to contradict that. So we do not need to guess. Each blank is rebuilt from a published relationship, using the other values already present in the same row. Observed cells are never touched, and no field is filled with a single mean, median or mode (1.2.4 shows what that would have cost).
# 
# #### 1.2.1 Missingness and the recovery route for each field (evidence `MISS-01`)

# %%
# ---------------------------------------------------------------
# 1.2.1 Missingness and the recovery route for each field
# ---------------------------------------------------------------
missing_raw = batches["missing"]                 # untouched input (strings)
missing_clean = missing_raw.copy()               # working copy; only blanks change
MISS_SRC = source_file["missing"]

# Each field's published relationship and the inputs it needs from the same row
TREATMENT = {
    "order_price":       ("cart x inferred current prices (PRICE-01..03)", ["shopping_cart"], "high"),
    "delivery_charges":  ("order-total formula rearranged", ["order_total", "order_price", "coupon_discount"], "high"),
    "order_total":       ("order-total formula", ["order_price", "coupon_discount", "delivery_charges"], "high"),
    "season":            ("calendar month of date", ["date"], "high"),
    "nearest_warehouse": ("haversine nearest warehouse", ["customer_lat", "customer_long"], "high"),
    "distance_to_nearest_warehouse": ("haversine distance to nearest warehouse", ["customer_lat", "customer_long"], "high"),
    "is_happy_customer": ("VADER rule on supplied review (VADER-01)", ["latest_customer_review"], "high"),
    "is_expedited_delivery": ("seasonal model: choose 0/1 with smaller residual (MODEL-01)",
                              ["season", "distance_to_nearest_warehouse", "is_happy_customer", "delivery_charges"], "medium"),
}

miss_rows = []
for field, (route, inputs, conf) in TREATMENT.items():
    blank_rows = missing_raw[missing_raw[field] == ""]
    inputs_present = (blank_rows[inputs] != "").all(axis=1)
    miss_rows.append({"field": field, "blank_cells": len(blank_rows),
                      "rows_with_all_inputs_observed": int(inputs_present.sum()),
                      "treatment": route, "confidence": conf})
miss_plan = pd.DataFrame(miss_rows)
display(miss_plan)
print("Total blank cells:", int(miss_plan["blank_cells"].sum()),
      "| rows with more than one blank:", int(((missing_raw == "").sum(axis=1) > 1).sum()))
assert (miss_plan["blank_cells"] == miss_plan["rows_with_all_inputs_observed"]).all(), \
    "A blank needs an input that is itself blank - impute in dependency order"

# %% [markdown]
# **What the table shows.** There are 81 blanks across eight fields (also `EDA-02`), and no row has more than one blank. So whatever a blank depends on is always observed in the same row, and the assertion checks this for every cell. No filled value is built on top of another filled value, so the order in which fields are filled cannot change the result.
# 
# **How each field is recovered, and why.**
# 
# | Field | Treatment | Reasoning |
# |---|---|---|
# | `order_price` | cart quantities x current unit prices, rounding each line then the sum | The inferred prices already reproduce all 490 observed prices in this batch (`PRICE-03`). The rearranged total formula gives a second, independent answer that we compare in 1.2.2. |
# | `delivery_charges` | `round(order_total - order_price x (1 - coupon/100), 2)` | This uses three observed, correct values and is exact up to rounding. We prefer it to the seasonal model, which is an estimate, and use the model only as a check. The model would be needed only if both the charge and the total were blank, and that does not happen in this batch. |
# | `order_total` | the published total formula | Fully determined by observed price, coupon and charge. |
# | `season` | calendar month of `date` | Every date in this batch is already `YYYY-MM-DD` (`EDA-03`). |
# | `nearest_warehouse`, `distance_to_nearest_warehouse` | haversine with R = 6371 km, smallest of the three warehouses | All customer coordinates here lie in Melbourne (`EDA-04`). In each affected row the other field of the pair is observed, which gives a direct check. |
# | `is_happy_customer` | VADER compound >= 0.05 on the review exactly as supplied; `No review submitted` counts as happy | The rule matched all 490 observed flags in this batch (`VADER-01`). |
# | `is_expedited_delivery` | season model evaluated with the flag at 0 and at 1; keep whichever reproduces the observed charge | No formula gives this flag directly. It is one of the model's predictors, though, and the charge, season, distance and happy flag are all observed. It is the only model-based fill, so it is logged as `medium` confidence (`AUDIT-DEF`). |

# %% [markdown]
# #### 1.2.2 Recover each blank and log it (evidence `MISS-02`)
# 
# `recover()` takes one blank cell and returns the rule-based value together with a second, independent check. The value goes into the working copy and into `recorder` in the same step, so the audit log can only describe changes the code actually made. Each log entry also carries its row-level check in the `evidence` column. Values are written the way the input file writes them: money to 2 dp, distance to 4 dp, no trailing zeros, and booleans as `True`/`False`.

# %%
# ---------------------------------------------------------------
# 1.2.2 Recover every blank from its published relationship
# ---------------------------------------------------------------
# fmt_num (h.fmt_num) and model_residual(r, expedited) are shared with 1.1.1

def recover(field, r):
    """Return (imputed text, cross-check note) for one blank cell of row r.
    Every input used is an observed value of the same row (MISS-01 shows none are blank)."""
    if field == "order_price":
        v = h.calculate_order_price(r["shopping_cart"], UNIT_PRICES)
        alt = h.price_from_total(r["order_total"], r["delivery_charges"], r["coupon_discount"])
        return fmt_num(v, 2), f"total-implied price {alt:.2f} (diff {abs(v - alt):.2f})"
    if field == "delivery_charges":
        v = h.delivery_from_total(r["order_total"], r["order_price"], r["coupon_discount"])
        exp_ = h.predict_delivery(SEASONAL_MODELS, r["season"], r["distance_to_nearest_warehouse"],
                                  r["is_expedited_delivery"], r["is_happy_customer"])
        return fmt_num(v, 2), f"seasonal model {exp_:.4f} (diff {abs(v - exp_):.4f})"
    if field == "order_total":
        v = h.calculate_order_total(r["order_price"], r["coupon_discount"], r["delivery_charges"])
        exp_ = h.predict_delivery(SEASONAL_MODELS, r["season"], r["distance_to_nearest_warehouse"],
                                  r["is_expedited_delivery"], r["is_happy_customer"])
        return fmt_num(v, 2), f"observed charge vs model diff {abs(float(r['delivery_charges']) - exp_):.4f}"
    if field == "season":
        return h.month_to_season(r["date"]), f"date {r['date']}"
    if field == "nearest_warehouse":
        name, dist = h.nearest_warehouse(r["customer_lat"], r["customer_long"], warehouses_df)
        return name, f"haversine {dist:.4f} vs observed distance {r['distance_to_nearest_warehouse']}"
    if field == "distance_to_nearest_warehouse":
        name, dist = h.nearest_warehouse(r["customer_lat"], r["customer_long"], warehouses_df)
        return fmt_num(dist, 4), f"nearest = {name}; observed warehouse {r['nearest_warehouse']}"
    if field == "is_happy_customer":
        comp = h.vader_compound(r["latest_customer_review"], vader)
        happy = h.vader_happy(r["latest_customer_review"], vader, VADER_THRESHOLD)
        note = "sentinel 'No review submitted'" if comp is None else f"compound {comp:.4f}"
        return h.bool_to_text(happy), note
    if field == "is_expedited_delivery":
        res0, res1 = model_residual(r, 0), model_residual(r, 1)
        choice = abs(res1) < abs(res0)
        return h.bool_to_text(choice), f"|resid| if False {abs(res0):.4f}, if True {abs(res1):.4f}"
    raise KeyError(field)

METHOD_TEXT = {
    "order_price": "sum(round(qty x inferred unit price, 2)) over cart, rounded to 2 dp",
    "delivery_charges": "round(order_total - order_price x (1 - coupon/100), 2)",
    "order_total": "round(order_price x (1 - coupon/100) + delivery_charges, 2)",
    "season": "Australian season of the calendar month of date",
    "nearest_warehouse": "warehouse with minimum haversine distance (R = 6371 km)",
    "distance_to_nearest_warehouse": "minimum haversine distance (R = 6371 km), 4 dp",
    "is_happy_customer": "VADER compound >= 0.05 on review as supplied; sentinel = True",
    "is_expedited_delivery": "seasonal delivery model evaluated with expedited 0 and 1; smaller |residual| kept",
}
EVIDENCE_TEXT = {
    "order_price": "1.2 MISS-02; PRICE-01..03 (prices reproduce 490/490 observed missing-batch prices)",
    "delivery_charges": "1.2 MISS-02; published total formula; cross-check vs MODEL-01",
    "order_total": "1.2 MISS-02; published total formula",
    "season": "1.2 MISS-02; EDA-03 calendar rule",
    "nearest_warehouse": "1.2 MISS-02; haversine; observed distance agrees",
    "distance_to_nearest_warehouse": "1.2 MISS-02; haversine; observed warehouse agrees",
    "is_happy_customer": "1.2 MISS-02; VADER-01 (rule matches 490/490 observed flags)",
    "is_expedited_delivery": "1.2 MISS-02; MODEL-01 held-out R2 >= 0.999999; residual margin in table",
}

imputations = []
for idx, r in missing_raw.iterrows():
    for field in TREATMENT:
        if r[field] != "":
            continue
        value, note = recover(field, r)
        missing_clean.at[idx, field] = value
        recorder.log(MISS_SRC, r["order_id"], field, "missing", r[field], value,
                     METHOD_TEXT[field], f"{EVIDENCE_TEXT[field]}; row check: {note}",
                     TREATMENT[field][2])
        imputations.append({"row": idx, "order_id": r["order_id"], "field": field,
                            "imputed": value, "cross_check": note})

imputation_table = pd.DataFrame(imputations)
print("Cells imputed:", len(imputation_table), "| audit records so far:", len(recorder))
with pd.option_context("display.max_rows", 100, "display.max_colwidth", 80):   # show all 81 fills
    display(imputation_table.drop(columns="row").sort_values(["field", "order_id"]).reset_index(drop=True))

# %% [markdown]
# **Reading the cross-checks.**
# - **`order_price`:** for all ten orders, the cart-based price equals the price implied by the observed total, charge and coupon, to the cent. Two separate calculations land on the same number.
# - **`delivery_charges`:** the formula values sit within 0.0047 AUD of what the seasonal model predicts. That is inside the model's own held-out error (`MODEL-01`, at most 0.0064). The small gap comes from the total being rounded to the cent, so we keep the exact formula value and do not swap in the model estimate.
# - **`nearest_warehouse` and `distance_to_nearest_warehouse`:** each filled warehouse has a haversine distance equal to the distance already in the row. Each filled distance belongs to the warehouse already named in the row. Each half of the pair confirms the other.
# - **`is_happy_customer`:** the score closest to the 0.05 cut-off is 0.0829, so none of the ten flags is borderline.

# %% [markdown]
# #### 1.2.3 Checks on the recovered batch (evidence `MISS-03`)

# %%
# ---------------------------------------------------------------
# 1.2.3 Checks on the recovered batch (evidence MISS-03)
# ---------------------------------------------------------------
# (a) margins behind the only model-based imputation
exp_rows = missing_raw[missing_raw["is_expedited_delivery"] == ""]
exp_margin = pd.DataFrame({
    "order_id": exp_rows["order_id"].to_numpy(),
    "season": exp_rows["season"].to_numpy(),
    "abs_resid_if_False": [abs(model_residual(r, 0)) for _, r in exp_rows.iterrows()],
    "abs_resid_if_True": [abs(model_residual(r, 1)) for _, r in exp_rows.iterrows()],
})
exp_margin["chosen"] = np.where(exp_margin["abs_resid_if_True"] < exp_margin["abs_resid_if_False"], "True", "False")
exp_margin["winning_resid"] = exp_margin[["abs_resid_if_False", "abs_resid_if_True"]].min(axis=1)
exp_margin["losing_resid"] = exp_margin[["abs_resid_if_False", "abs_resid_if_True"]].max(axis=1)
print("Expedited-flag inference: winning vs losing residual (AUD)")
display(exp_margin.round(4))

# (b) recovered charges (from the total formula) compared with the independent seasonal model
dc_rows = imputation_table.loc[imputation_table["field"] == "delivery_charges", "row"]
dc_gap = [abs(model_residual(missing_clean.loc[i], missing_clean.at[i, "is_expedited_delivery"])) for i in dc_rows]

# (c) structural miss_check_rows and every published rule on the completed batch
changed = (missing_clean != missing_raw)
post_rules = h.rule_checks(missing_clean, warehouses_df, UNIT_PRICES, vader, SEASONAL_MODELS,
                           threshold=VADER_THRESHOLD, delivery_tol=DELIVERY_TOL)
miss_check_rows = [
    ("MISS-03a rows / distinct IDs / same ID order", f"{len(missing_clean)} / {missing_clean['order_id'].nunique()} / "
     f"{(missing_clean['order_id'] == missing_raw['order_id']).all()}",
     len(missing_clean) == 500 and missing_clean["order_id"].nunique() == 500),
    ("MISS-03b blank cells remaining", int((missing_clean == "").sum().sum()),
     int((missing_clean == "").sum().sum()) == 0),
    ("MISS-03c changed cells = originally blank cells", f"{int(changed.sum().sum())} changed; "
     f"{int((changed & (missing_raw != '')).sum().sum())} observed cells altered",
     bool((changed == (missing_raw == "")).all().all())),
    ("MISS-03d audit records for this batch = changed cells",
     int((recorder.to_frame()["source_file"] == MISS_SRC).sum()),
     int((recorder.to_frame()["source_file"] == MISS_SRC).sum()) == int(changed.sum().sum())),
    ("MISS-03e rule failures after recovery (all 12 rules)", int((post_rules == False).sum().sum()),
     int((post_rules == False).sum().sum()) == 0),
    ("MISS-03f rule checks not evaluable after recovery", int(post_rules.isna().sum().sum()),
     int(post_rules.isna().sum().sum()) == 0),
    ("MISS-03g max |total-derived charge - model| (AUD)", round(max(dc_gap), 4), max(dc_gap) <= 0.08),
    ("MISS-03h smallest losing residual for expedited flag (AUD)", round(exp_margin["losing_resid"].min(), 4),
     exp_margin["losing_resid"].min() > 100 * exp_margin["winning_resid"].max()),
]
miss_checks = pd.DataFrame(miss_check_rows, columns=["check", "observed", "pass"])
display(miss_checks)
assert miss_checks["pass"].all(), "A missing-batch check failed - investigate before export"

# %% [markdown]
# **What the checks tell us.**
# - **Expedited flag.** In all ten rows the chosen flag reproduces the observed charge within 0.004 AUD. The other choice misses by 10 to 13 AUD, roughly the size of that season's expedited surcharge. Model error is under a cent, so it could not flip any of these decisions.
#   - The one way this could go wrong is if the observed charge were itself wrong. The batch guarantee and the clean delivery-rule result for this batch (`RULE-01`) rule that out.
# - **Structure and preservation.** There are still 500 rows with the same IDs in the same order, and no blanks are left. Exactly the 81 cells that were blank have changed and no observed cell has. There are 81 audit records for this file, one for each change.
# - **Business rules.** Every row now passes all 12 rule checks, and none is left unevaluable. The rules cover cart price, total arithmetic, season, warehouse, distance, VADER and the delivery model.
# 
# Passing the rules shows the completed rows are internally consistent. It cannot, on its own, rule out a wrong value that happens to be consistent. That is why each fill also has an independent check in `MISS-02`. Task 2 repeats these checks after reading the exported CSV back from disk.

# %% [markdown]
# #### 1.2.4 Why not a blanket fill? (evidence `MISS-04`)

# %%
# ---------------------------------------------------------------
# 1.2.4 What a blanket fill would have done instead (evidence MISS-04, diagnostic only)
# ---------------------------------------------------------------
# Not used for any output. It shows why the spec rules out one mean/median/mode:
# each blanket value is compared with the rule-based value already validated in MISS-03.
MISS_TOLERANCE = {"order_price": 0.01, "order_total": 0.01,
             "delivery_charges": 0.08, "distance_to_nearest_warehouse": 0.0001}
blanket_rows = []
for field in TREATMENT:
    blank = missing_raw[field] == ""
    observed_vals = missing_raw.loc[~blank, field]
    recovered = missing_clean.loc[blank, field]
    if field in MISS_TOLERANCE:
        obs_num, rec_num = observed_vals.astype(float), recovered.astype(float)
        for label, fill in [("mean", obs_num.mean()), ("median", obs_num.median())]:
            off = (rec_num - fill).abs()
            blanket_rows.append({"field": field, "blanket_fill": f"{label} = {fill:.2f}",
                                 "cells": int(blank.sum()),
                                 "outside_tolerance": int((off > MISS_TOLERANCE[field] + 1e-9).sum()),
                                 "mean_abs_error": round(off.mean(), 2)})
    else:
        mode = observed_vals.mode().iloc[0]
        blanket_rows.append({"field": field, "blanket_fill": f"mode = {mode}",
                             "cells": int(blank.sum()),
                             "outside_tolerance": int((recovered != mode).sum()),
                             "mean_abs_error": np.nan})
blanket = pd.DataFrame(blanket_rows)
display(blanket)
print(f"A blanket fill would contradict {int(blanket.groupby('field')['outside_tolerance'].min().sum())} "
      f"of 81 recovered cells even using the better of mean/median for each numeric field.")

# %% [markdown]
# **Interpretation.** This comparison is diagnostic only; nothing from it is written to the output.
# - **Numeric fields.** Filling a field with its column mean or median would put every one of the 40 numeric cells outside the accepted tolerance. Prices and totals would be off by thousands of dollars, because order values depend on cart contents, not on a typical order.
# - **Categorical fields.** The most common value would be wrong for 7 of 10 seasons, 7 of 11 warehouses and half of the two flags. Season depends on the date, the warehouse on location, happiness on the review and the expedited flag on the charge. A field-wide average ignores the very information that determines the value.
# 
# Across the batch, a blanket approach would contradict 64 of the 81 recovered cells. The rule-based approach recovers all 81 with independent support.

# %% [markdown]
# ### 1.3 Outlier data - identify and remove anomalous rows
# 
# In this batch only `delivery_charges` can be anomalous. So the question for each order is: *does the charge match what this season's model predicts from the order's own distance, expedited flag and happy flag?* That is a question about the **residual**, not about whether the charge is large. Orders that fail are removed whole. We do not repair them, because the spec asks for removal and a repaired charge would be our estimate presented as data.
# 
# #### 1.3.1 Residuals from the seasonal models (evidence `OUT-01`)

# %%
# ---------------------------------------------------------------
# 1.3.1 Seasonal residuals for every outlier-batch order (evidence OUT-01)
# ---------------------------------------------------------------
outlier_raw = batches["outlier"]
OUT_SRC = source_file["outlier"]

# Model quality restated from MODEL-01: trained on the missing batch only, so the
# anomalies being detected here cannot have influenced the fitted coefficients.
print("Seasonal models used for residuals (MODEL-01, held-out evaluation, random_state=42):")
display(model_results.set_index("season")[["n_clean", "n_train", "n_test", "heldout_R2",
                                           "heldout_MAE", "heldout_max_abs_resid"]].round(6))

out_df = h.model_frame(outlier_raw)
out_df["expected"] = out_df["delivery_charges"] - h.delivery_residuals(outlier_raw, SEASONAL_MODELS).to_numpy()
out_df["residual"] = out_df["delivery_charges"] - out_df["expected"]

# Robust scale per season: median and MAD are barely moved by a few anomalies
def robust_z(x):
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    if mad == 0:                      # all residuals identical: z undefined, stop and investigate
        raise ValueError("MAD is zero - robust z-score undefined")
    return 0.6745 * (x - med) / mad, med, mad

out_df["robust_z"] = np.nan
scale_rows = []
for season in h.SEASONS:
    mask = out_df["season"] == season
    z, med, mad = robust_z(out_df.loc[mask, "residual"].to_numpy())
    out_df.loc[mask, "robust_z"] = z
    scale_rows.append({"season": season, "orders": int(mask.sum()),
                       "median_resid": med, "MAD": mad, "robust_SD (1.4826 x MAD)": 1.4826 * mad})
display(pd.DataFrame(scale_rows).set_index("season").round(5))

fig_out, axes_out = plt.subplots(1, 2, figsize=(14, 4.2))
for i, season in enumerate(h.SEASONS):
    part = out_df[out_df["season"] == season]
    jitter = i + np.random.default_rng(RANDOM_STATE).uniform(-0.25, 0.25, len(part))
    axes_out[0].scatter(jitter, part["residual"], s=10, alpha=0.6)
axes_out[0].set_xticks(range(4)); axes_out[0].set_xticklabels(h.SEASONS)
axes_out[0].axhline(0, color="black", lw=0.8)
axes_out[0].set_ylabel("observed - expected charge (AUD)")
axes_out[0].set_title("Residuals by season (all 500 orders)")
abs_sorted = np.sort(out_df["residual"].abs().to_numpy())
axes_out[1].semilogy(np.arange(1, len(abs_sorted) + 1), abs_sorted + 1e-6, marker=".", lw=0)
axes_out[1].set_xlabel("orders ranked by |residual|"); axes_out[1].set_ylabel("|residual| (AUD, log scale)")
axes_out[1].set_title("Ranked |residual|: a gap of three orders of magnitude")
fig_out.suptitle("Figure 5 - Outlier batch: seasonal-model residuals")
plt.tight_layout(); plt.show()

# %% [markdown]
# **Which model, and how good it is.** The residuals use the four `MODEL-01` models, which were trained only on the missing batch. Because they never saw the outlier batch, the anomalies cannot drag the fitted lines towards themselves, which would make them harder to spot. Held-out results per season (80/20 split, `random_state=42`):
# - 20 to 27 test orders per season;
# - R² at least 0.999999;
# - MAE 0.0024 to 0.0029 AUD;
# - worst held-out error 0.0064 AUD.
# 
# **What normal looks like.** Within each season, the median residual is about 0.001 AUD and the robust SD (1.4826 x MAD) is about 0.004 AUD. That is cent-rounding noise. In Figure 5 nearly every order sits on the zero line, with a small group well above it. The ranked plot on a log scale makes the gap obvious: |residual| jumps from 0.006 AUD straight to 6.2 AUD with nothing in between.

# %% [markdown]
# #### 1.3.2 Decision rule and its sensitivity (evidence `OUT-02`)

# %%
# ---------------------------------------------------------------
# 1.3.2 Decision rule and its sensitivity (evidence OUT-02)
# ---------------------------------------------------------------
ROBUST_Z_CUTOFF = 3.5      # Iglewicz & Hoaglin (1993) modified z-score cut-off
out_df["is_outlier"] = out_df["robust_z"].abs() > ROBUST_Z_CUTOFF

out_flagged = out_df[out_df["is_outlier"]]
out_kept = out_df[~out_df["is_outlier"]]
print(f"Flagged: {len(out_flagged)} | retained: {len(out_kept)}")
print(f"Largest retained |residual| = {out_kept['residual'].abs().max():.4f} AUD "
      f"(|robust z| {out_kept['robust_z'].abs().max():.2f}); "
      f"smallest flagged |residual| = {out_flagged['residual'].abs().min():.4f} AUD "
      f"(|robust z| {out_flagged['robust_z'].abs().min():.0f})")
print("Flagged by season:", out_flagged["season"].value_counts().reindex(h.SEASONS).to_dict())
print("All flagged residuals positive (charge inflated):", bool((out_flagged["residual"] > 0).all()))

# Sensitivity: does the decision depend on the exact cut-off?
out_sens = []
for z in [3.0, 3.5, 5, 10, 50, 100, 1000]:
    s = out_df["robust_z"].abs() > z
    out_sens.append({"rule": f"|robust z| > {z}", "flagged": int(s.sum()),
                 "same_set_as_chosen": bool((s == out_df["is_outlier"]).all())})
for t in [0.01, 0.05, 0.08, 0.5, 1.0, 3.0, 6.0]:
    s = out_df["residual"].abs() > t
    out_sens.append({"rule": f"|residual| > {t} AUD", "flagged": int(s.sum()),
                 "same_set_as_chosen": bool((s == out_df["is_outlier"]).all())})
display(pd.DataFrame(out_sens))

# Independent corroboration: order_total was computed with the ORIGINAL charge.
# Rearranging the total formula gives the charge the total implies.
implied = outlier_raw.apply(lambda r: h.delivery_from_total(r["order_total"], r["order_price"],
                                                            r["coupon_discount"]), axis=1).to_numpy()
out_df["total_implied_charge"] = implied
out_df["total_formula_ok"] = rule_results["outlier"]["total_matches_formula"].to_numpy()
out_corr = pd.DataFrame({
    "group": ["flagged", "retained"],
    "orders": [len(out_flagged), len(out_kept)],
    "total_formula_fails": [int((~out_df.loc[out_df.is_outlier, "total_formula_ok"]).sum()),
                            int((~out_df.loc[~out_df.is_outlier, "total_formula_ok"]).sum())],
    "max |total-implied charge - model| (AUD)": [
        (out_df.loc[out_df.is_outlier, "total_implied_charge"] - out_df.loc[out_df.is_outlier, "expected"]).abs().max(),
        (out_df.loc[~out_df.is_outlier, "total_implied_charge"] - out_df.loc[~out_df.is_outlier, "expected"]).abs().max()],
})
display(out_corr.round(4))

# What a raw-value screen (1.5 x IQR on delivery_charges) would have done instead
q1, q3 = out_df["delivery_charges"].quantile([0.25, 0.75])
raw_flag = (out_df["delivery_charges"] < q1 - 1.5 * (q3 - q1)) | (out_df["delivery_charges"] > q3 + 1.5 * (q3 - q1))
print(f"Raw 1.5xIQR screen on the charge itself: flags {int(raw_flag.sum())}, "
      f"of which {int((raw_flag & out_df.is_outlier).sum())} are residual outliers; "
      f"misses {int((~raw_flag & out_df.is_outlier).sum())} residual outliers "
      f"and would delete {int((raw_flag & ~out_df.is_outlier).sum())} valid orders.")

# %% [markdown]
# **The rule.** An order is flagged when the modified z-score of its residual, computed within its own season, is above 3.5: |0.6745 (r - median) / MAD| > 3.5 (Iglewicz and Hoaglin, 1993). We chose it for three reasons:
# - the residual already accounts for season and all three predictors, which is what the spec asks for;
# - median and MAD are robust, so the anomalies cannot inflate the spread and hide themselves, as they could with a mean and standard deviation;
# - 3.5 is the standard cut-off for this statistic, so it was not tuned to get a particular answer.
# 
# It flags **25 orders**: Summer 9, Autumn 8, Winter 5 and Spring 3.
# 
# **Does the exact cut-off matter?** No. The largest retained |z| is 1.78 and the smallest flagged |z| is 1492. Any robust cut-off from 3 to 1000, or any plain threshold from 0.01 to 6 AUD, picks the same 25 orders.
# 
# **A second, independent signal.** `order_total` is guaranteed correct in this batch, so it was calculated with each order's *original* charge. Working backwards from the total therefore tells us what the charge should have been.
# - For all 25 flagged orders, the total formula fails, and the charge implied by the total matches the model's expected charge within 0.0044 AUD.
# - For all 475 retained orders, the formula holds.
# 
# So the regression and the arithmetic, two unrelated checks, point to the same rows and the same field. The flagged residuals are also all positive and take only four values (+6.25, +9.50, +14.75 and +22.00 AUD). These look like fixed amounts added to the true charge, not random error.
# 
# **Why not just flag big charges?** A 1.5 x IQR screen on the raw charge would flag 20 orders, but only 10 of them are anomalies. It would miss 15 inflated charges that still look ordinary in size, and delete 10 legitimate expensive deliveries.

# %% [markdown]
# #### 1.3.3 Unusual but valid orders, and robustness to the training source (evidence `OUT-03`)

# %%
# ---------------------------------------------------------------
# 1.3.3 Unusual but valid orders, and robustness of the model source (evidence OUT-03)
# ---------------------------------------------------------------
# (a) The most expensive deliveries: high charge is not the same as high residual
out_top = out_df.sort_values("delivery_charges", ascending=False).head(12)
display(out_top[["order_id", "season", "distance_to_nearest_warehouse", "is_expedited_delivery",
             "is_happy_customer", "delivery_charges", "expected", "residual", "is_outlier"]].round(4))
print("Flagged charges range:", out_flagged["delivery_charges"].min(), "-", out_flagged["delivery_charges"].max(),
      "| retained charges range:", out_kept["delivery_charges"].min(), "-", out_kept["delivery_charges"].max())

# (b) Retained orders at the edges of the predictor space still fit the model
out_edge = out_kept[(out_kept["distance_to_nearest_warehouse"] >= out_kept["distance_to_nearest_warehouse"].quantile(0.95))
            | (out_kept["delivery_charges"] >= out_kept["delivery_charges"].quantile(0.95))]
print(f"Retained orders in the top 5% of distance or charge: {len(out_edge)}, "
      f"max |residual| among them {out_edge['residual'].abs().max():.4f} AUD")

# (c) Refit the four seasonal models on the RETAINED outlier-batch rows only and
#     re-score all 500 orders: does the decision depend on using the missing batch?
from sklearn.linear_model import LinearRegression
refit_rows, refit_resid = [], pd.Series(np.nan, index=out_df.index)
for season in h.SEASONS:
    tr = out_kept[out_kept["season"] == season]
    mdl = LinearRegression().fit(tr[h.MODEL_PREDICTORS], tr["delivery_charges"])
    allp = out_df[out_df["season"] == season]
    refit_resid[allp.index] = allp["delivery_charges"] - mdl.predict(allp[h.MODEL_PREDICTORS])
    base = SEASONAL_MODELS[season]
    refit_rows.append({"season": season, "n_fit": len(tr),
                       "max |coef diff| vs MODEL-01": float(np.max(np.abs(
                           np.r_[mdl.intercept_, mdl.coef_] - np.r_[base.intercept_, base.coef_])))})
display(pd.DataFrame(refit_rows).round(5))
refit_flag = pd.Series(False, index=out_df.index)
for season in h.SEASONS:
    m_ = out_df["season"] == season
    refit_flag[m_] = np.abs(robust_z(refit_resid[m_].to_numpy())[0]) > ROBUST_Z_CUTOFF
print("Refit-model decision identical to chosen rule:", bool((refit_flag == out_df["is_outlier"]).all()))

fig_out, ax_out = plt.subplots(figsize=(8, 4))
ax_out.scatter(out_kept["expected"], out_kept["delivery_charges"], s=10, label=f"retained (n={len(out_kept)})")
ax_out.scatter(out_flagged["expected"], out_flagged["delivery_charges"], s=30, color="crimson", marker="x",
           label=f"removed (n={len(out_flagged)})")
lim = [out_df[["expected", "delivery_charges"]].min().min() - 1, out_df[["expected", "delivery_charges"]].max().max() + 1]
ax_out.plot(lim, lim, color="black", lw=0.8, label="observed = expected")
ax_out.set_xlabel("expected charge from seasonal model (AUD)"); ax_out.set_ylabel("observed charge (AUD)")
ax_out.set_title("Figure 6 - Removed orders sit off the line, high valid charges stay on it")
ax_out.legend(fontsize=8); plt.tight_layout(); plt.show()

# %% [markdown]
# **What this shows.**
# - **Expensive deliveries can be valid.** Four of the 12 largest charges (33.08, 32.16, 30.55 and 30.08 AUD) are kept. They are Winter expedited deliveries, three of them to unhappy customers, and the model predicts each to within 0.005 AUD. Removed charges run from 14.98 to 44.98 AUD and retained charges from 7.43 to 33.08 AUD. The two ranges overlap, which is exactly why the decision has to rest on the residual (Figure 6).
# - **Orders at the edges stay.** 48 retained orders are in the top 5% for distance or charge, and none is more than 0.0058 AUD from its prediction. They are unusual orders, correctly charged.
# - **The result does not depend on where the model was trained.** Refitting the four models on the 475 retained outlier-batch orders gives coefficients within 0.0017 of `MODEL-01`, and re-scoring all 500 orders flags the same 25.
# - **Limitation.** An error of only a few cents would look like rounding noise and could not be detected by any residual method. The empty gap between 0.006 and 6.2 AUD suggests there are none in this batch.

# %% [markdown]
# #### 1.3.4 Remove flagged rows, log removals and check retained rows (evidence `OUT-04`)

# %%
# ---------------------------------------------------------------
# 1.3.4 Remove out_flagged rows, log removals, check retained rows (evidence OUT-04)
# ---------------------------------------------------------------
removed_ids = out_df.loc[out_df["is_outlier"], "order_id"].tolist()
outlier_clean = outlier_raw[~outlier_raw["order_id"].isin(removed_ids)].copy()   # rows removed, nothing edited

for oid in removed_ids:
    row = out_df[out_df["order_id"] == oid].iloc[0]
    recorder.log_removal(
        OUT_SRC, oid, outlier_raw.loc[outlier_raw["order_id"] == oid, "delivery_charges"].iloc[0],
        method=(f"row removed: seasonal-model residual robust z > {ROBUST_Z_CUTOFF} "
                f"(residual {row['residual']:+.2f} AUD vs expected {row['expected']:.2f})"),
        evidence="1.3 OUT-01/OUT-02 (MODEL-01 residual, sensitivity, total-implied charge agrees with model); OUT-03 refit",
        confidence="medium")

print("Removed order IDs:", ", ".join(sorted(removed_ids)))

retained_rules = h.rule_checks(outlier_clean, warehouses_df, UNIT_PRICES, vader, SEASONAL_MODELS,
                               threshold=VADER_THRESHOLD, delivery_tol=DELIVERY_TOL)
same_cells = outlier_clean.equals(outlier_raw.loc[outlier_clean.index])
out_checks = pd.DataFrame([
    ("OUT-04a retained + removed = 500 distinct input IDs",
     f"{len(outlier_clean)} + {len(removed_ids)}",
     len(outlier_clean) + len(removed_ids) == 500
     and set(outlier_clean["order_id"]) | set(removed_ids) == set(outlier_raw["order_id"])),
    ("OUT-04b retained IDs unique and all from the input", outlier_clean["order_id"].nunique(),
     outlier_clean["order_id"].is_unique and outlier_clean["order_id"].isin(outlier_raw["order_id"]).all()),
    ("OUT-04c every retained cell identical to the input", same_cells, same_cells),
    ("OUT-04d rule failures in retained rows (all 12 rules)", int((retained_rules == False).sum().sum()),
     int((retained_rules == False).sum().sum()) == 0),
    ("OUT-04e max |residual| in retained rows (AUD)", round(out_kept["residual"].abs().max(), 4),
     out_kept["residual"].abs().max() < 0.08),
    ("OUT-04f removal records in audit log", int((recorder.to_frame()["source_file"] == OUT_SRC).sum()),
     int((recorder.to_frame()["source_file"] == OUT_SRC).sum()) == len(removed_ids)),
], columns=["check", "observed", "pass"])
display(out_checks)
assert out_checks["pass"].all(), "An outlier-batch check failed - investigate before export"

# %% [markdown]
# **What the checks tell us.**
# - **Removal only.** The 25 flagged orders are removed whole. Nothing in the 475 kept rows is edited, and `OUT-04c` confirms this by comparing every retained cell with the input.
# - **Reconciliation.** Kept plus removed IDs reconcile exactly with the 500 input IDs.
# - **Kept rows.** Every kept row passes all 12 rule checks, and the largest residual left in the file is 0.0061 AUD.
# - **Audit records.** Each removal is logged as `outlier_row` on `delivery_charges`, with the original charge and `ROW_REMOVED`. The method column records that row's residual and expected charge.
# - **Confidence.** Removals are `medium` under `AUDIT-DEF` because they rest on a fitted model. The total-formula agreement above makes the case considerably stronger than the label alone suggests.
# 
# Reference: Iglewicz, B. and Hoaglin, D. C. (1993). *How to Detect and Handle Outliers*. Milwaukee: ASQC Quality Press.

# %% [markdown]
# ### 1.4 Export the three cleaned CSVs
# 
# The cell below writes the three required files from the working copies built in 1.1, 1.2 and 1.3. Each keeps the original 16 columns, column order and units, with no index column. The dirty and missing outputs keep all 500 order IDs; the outlier output keeps only the 475 retained IDs. No Task 3 scaling or transformation is applied to these files.

# %%
# ---------------------------------------------------------------
# 1.4 Export the three cleaned CSVs (original 16 columns, no index, UTF-8)
# ---------------------------------------------------------------
CLEAN_OUTPUTS = {
    "dirty":   (dirty_clean, DIRTY_OUTPUT),     # 1.1 - all 500 rows
    "missing": (missing_clean, MISSING_OUTPUT), # 1.2 - all 500 rows
    "outlier": (outlier_clean, OUTLIER_OUTPUT), # 1.3 - retained rows only
}
for name, (frame, path) in CLEAN_OUTPUTS.items():
    h.write_clean_csv(frame, path)
    print(f"{name:8s} -> {path.as_posix():32s} rows={len(frame)}")


# %% [markdown]
# The dirty, missing and outlier outputs come from 1.1, 1.2 and 1.3. Every file goes through `h.write_clean_csv`, which enforces the original 16-column order, unique order IDs, UTF-8 and no pandas index. Values keep the source's units and representation, and no Task 3 transformation touches these files. Section 2.2 reads them back from disk and re-runs every check.

# %% [markdown]
# ## Task 2 - Audit trail and validation (2 marks)
# 
# ### 2.1 Generate the field-level audit log (evidence `AUDIT-01`)
# 
# The audit log is not reconstructed after the fact. Every repair in 1.1, every imputation in 1.2 and every removal in 1.3 called `recorder.log(...)` or `recorder.log_removal(...)` at the moment the value was changed, so this section only exports what the code actually did. The spec's conventions are enforced by `h.ChangeRecorder` (1.0.9): `<MISSING>` for an empty original, `delivery_charges` / `ROW_REMOVED` / `outlier_row` for a removed outlier, the exact input filename in `source_file`, and one of the three defined confidence levels.

# %%
# ---------------------------------------------------------------
# 2.1 Export audit_log.csv from the change recorder (evidence AUDIT-01)
# ---------------------------------------------------------------
import re

audit_df = recorder.to_frame()

# Guards before writing: exact columns, allowed values, one entry per changed field/removed row
assert list(audit_df.columns) == h.AUDIT_COLUMNS, "audit columns or order differ from the spec"
assert audit_df["issue_type"].isin(h.ISSUE_TYPES).all()
assert audit_df["confidence"].isin(list(h.CONFIDENCE_LEVELS)).all()
assert not audit_df.duplicated(["source_file", "record_key", "field_name"]).any(), "duplicate audit entry"

audit_df.to_csv(AUDIT_OUTPUT, index=False, encoding="utf-8")
print(f"audit_log.csv -> {AUDIT_OUTPUT.as_posix()} | rows = {len(audit_df)}")

# (a) What was logged, by file, issue type and confidence
display(audit_df.groupby(["source_file", "issue_type", "confidence"]).size()
        .rename("rows").reset_index())
display(pd.crosstab(audit_df["field_name"], audit_df["issue_type"], margins=True, margins_name="total"))

# (b) Confidence levels used in the log (defined once in 1.0.9, AUDIT-DEF)
conf_table = pd.DataFrame({"level": list(h.CONFIDENCE_LEVELS),
                           "definition": list(h.CONFIDENCE_LEVELS.values())})
conf_table["rows_in_log"] = conf_table["level"].map(audit_df["confidence"].value_counts()).fillna(0).astype(int)
with pd.option_context("display.max_colwidth", 200):
    display(conf_table)

# (c) Evidence index: every ID cited in the evidence column must point to a notebook section
EVIDENCE_INDEX = {
    "ENV-01": "0.2 frozen VADER resource", "EDA-01": "1.0.1 structure and keys",
    "EDA-02": "1.0.2 missingness", "EDA-03": "1.0.3 categories and dates",
    "EDA-04": "1.0.4 numeric distributions and locations",
    **{f"PRICE-0{i}": "1.0.5 current unit prices" for i in range(1, 5)},
    "VADER-01": "1.0.6 VADER rule", "MODEL-01": "1.0.7 seasonal delivery models",
    "RULE-01": "1.0.8 business-rule consistency", "AUDIT-DEF": "1.0.9 confidence levels",
    "DIRTY-01": "1.1.1 single-field diagnosis", "DIRTY-02": "1.1.2 repair and log",
    "DIRTY-03": "1.1.3 dirty checks", "DIRTY-04": "1.1.4 naive alternative",
    "MISS-01": "1.2.1 missingness and routes", "MISS-02": "1.2.2 recovery and log",
    "MISS-03": "1.2.3 missing checks", "MISS-04": "1.2.4 blanket-fill comparison",
    "OUT-01": "1.3.1 seasonal residuals", "OUT-02": "1.3.2 decision rule and sensitivity",
    "OUT-03": "1.3.3 valid unusual orders, refit", "OUT-04": "1.3.4 removal and retained checks",
    "AUDIT-01": "2.1 audit log", "VAL": "2.2 read-back validation",
}
ID_PATTERN = re.compile(r"\b(?:[A-Z]+-\d{2}|AUDIT-DEF)\b")
cited = audit_df["evidence"].map(lambda s: sorted(set(ID_PATTERN.findall(s))))
cited_ids = sorted({i for ids in cited for i in ids})
print("Evidence IDs cited in the log:", ", ".join(cited_ids))
print("Rows citing at least one evidence ID:", int(cited.map(bool).sum()), "of", len(audit_df),
      "| IDs not in the evidence index:", [i for i in cited_ids if i not in EVIDENCE_INDEX])

# (d) One example per issue type, shown in full
with pd.option_context("display.max_colwidth", 400):
    display(audit_df.groupby("issue_type", sort=False).head(1).T)

# %% [markdown]
# **What the log contains.** `audit_log.csv` has **187 rows**, one per change the code made:
# - 81 `dirty` rows, one for each repaired dirty-batch row (9 warehouse names and 8 each of the other nine fields);
# - 81 `missing` rows, one for each recovered blank;
# - 25 `outlier_row` rows, one for each removed order.
# 
# Unchanged cells are not logged. The 8 date rows are included because rewriting a date as `YYYY-MM-DD` changes the stored value as the spec requires; this is not a harmless CSV quoting change.
# 
# **Confidence levels.** These are defined once in 1.0.9 (`AUDIT-DEF`) and applied by rule, not case by case:
# 
# | Level | Meaning | Where it is used | Rows |
# |---|---|---|---|
# | `high` | The value follows from a published deterministic rule (cart x prices, total formula, calendar, haversine, VADER) or an unambiguous representation fix, and the repaired row then passes every independent check | 73 dirty repairs, 71 missing-value recoveries (including charges recovered from the total formula) | 144 |
# | `medium` | The value or decision depends on a fitted seasonal delivery model, backed by strong held-out evidence | 8 dirty and 10 missing `is_expedited_delivery` values; 25 outlier removals | 43 |
# | `low` | An ambiguous case where more than one repair is plausible; the chosen option and the alternative are explained | none | 0 |
# 
# No row is `low`, and that is a result rather than an omission. `DIRTY-01` stops the run unless every failing row has exactly one repairing field, and `MISS-01` stops it unless every blank's inputs are observed. A genuinely ambiguous row would have halted the run before anything was logged.
# 
# **Traceability.** The `method` column states the rule or calculation. The `evidence` column starts with the section and evidence ID (for example `1.1 DIRTY-01`, `1.2 MISS-02`, `1.3 OUT-01/OUT-02`), followed by a check value for that row, such as the residual under the old and new expedited flag or the price implied by the total. All 187 rows cite at least one ID, and every cited ID resolves to a section in `EVIDENCE_INDEX`. Section 2.2 re-checks this from the file on disk (`VAL-20`) and reconciles every row against the actual differences between inputs and outputs (`VAL-19`).

# %% [markdown]
# ### 2.2 Read back and validate the submitted outputs (evidence `VAL-01` to `VAL-22`)
# 
# Every check below reads the **files on disk**, not the in-memory frames that produced them, so a writing problem (wrong column order, an index column, lost precision, a quoting issue) would be caught. The checks are wrapped in one function, `validate_outputs()`, so that the same code can also be run on deliberately damaged copies (2.2.3) to show the checks are able to fail.
# 
# Each check records the observed result, what was expected, PASS/FAIL and what a pass does and does not establish. The coverage table at the end of this section maps every bullet of the spec's validation list to the checks that address it.

# %% [markdown]
# #### 2.2.1 Read-back checks on files, keys, rules, preservation and the audit log

# %%
# ---------------------------------------------------------------
# 2.2.1 Read back the four submitted files and validate them (evidence VAL-01..VAL-19)
# ---------------------------------------------------------------
OUTPUT_FILES = {name: path for name, (_, path) in CLEAN_OUTPUTS.items()}
readback = {name: h.read_raw_csv(path) for name, path in OUTPUT_FILES.items()}   # strings, blanks stay ''
audit_rb = h.read_raw_csv(AUDIT_OUTPUT)

ISSUE_BY_BATCH = {"dirty": "dirty", "missing": "missing", "outlier": "outlier_row"}
MONEY = ["order_price", "delivery_charges", "order_total"]
NUMERIC = MONEY + ["customer_lat", "customer_long", "coupon_discount", "distance_to_nearest_warehouse"]
DECIMALS = {**{c: 2 for c in MONEY}, "distance_to_nearest_warehouse": 4}


def decimals(text):
    """Number of decimal places as written ('12.5' -> 1, '8' -> 0)."""
    return len(text.split(".")[1]) if "." in text else 0


def diff_against_input(outs):
    """Every cell that differs between an input batch and its output, plus removed rows,
    expressed in the audit log's own terms (source_file, record_key, field_name, ...)."""
    rows = []
    for name, out in outs.items():
        src, raw_df = source_file[name], batches[name]
        r = raw_df.set_index("order_id")
        o = out.set_index("order_id")
        common = o.index.intersection(r.index)
        cols = [c for c in h.OUTPUT_COLUMNS if c != "order_id" and c in o.columns]
        neq = r.loc[common, cols].to_numpy() != o.loc[common, cols].to_numpy()
        for i, j in zip(*np.nonzero(neq)):
            oid, field = common[i], cols[j]
            orig = r.at[oid, field]
            rows.append((src, oid, field, ISSUE_BY_BATCH[name],
                         h.MISSING_TOKEN if orig == "" else orig, o.at[oid, field]))
        for oid in r.index.difference(o.index):                     # rows no longer present
            rows.append((src, oid, "delivery_charges", ISSUE_BY_BATCH[name],
                         r.at[oid, "delivery_charges"], h.ROW_REMOVED_TOKEN))
    return pd.DataFrame(rows, columns=h.AUDIT_COLUMNS[:6])


def validate_outputs(outs, audit):
    """Run every read-back check. `outs` maps batch name -> output frame (strings).
    Returns (checks DataFrame, rule results per batch)."""
    res = []
    def add(cid, area, check, observed, expected, passed, meaning):
        res.append({"id": cid, "area": area, "check": check, "observed": str(observed),
                    "expected": str(expected), "result": "PASS" if bool(passed) else "FAIL",
                    "what a pass shows": meaning})

    # --- schema and completeness -------------------------------------------------
    schema_ok = {n: list(d.columns) == h.OUTPUT_COLUMNS for n, d in outs.items()}
    add("VAL-01", "schema", "16 columns, exact names and order, no index column (3 CSVs)",
        schema_ok, "all True", all(schema_ok.values()),
        "Each CSV is structurally assessable; no extra/renamed/reordered columns.")
    add("VAL-02", "schema", "audit_log.csv has the 9 required columns in order",
        list(audit.columns) == h.AUDIT_COLUMNS, True, list(audit.columns) == h.AUDIT_COLUMNS,
        "The log matches the specified layout.")
    blanks = {n: int((d == "").sum().sum()) for n, d in outs.items()}
    add("VAL-03", "completeness", "blank cells in the three CSVs", blanks, "0 in each",
        sum(blanks.values()) == 0,
        "Every required field is present, including the 81 recovered cells.")

    # --- parseable values and representation ---------------------------------------
    bad = {}
    for n, d in outs.items():
        cols = [c for c in h.OUTPUT_COLUMNS if c in d.columns]
        num_bad = int(sum(pd.to_numeric(d[c], errors="coerce").isna().sum() for c in NUMERIC if c in cols))
        bool_bad = int(sum((~d[c].map(h.is_valid_boolean_text)).sum()
                           for c in ["is_expedited_delivery", "is_happy_customer"] if c in cols))
        date_bad = int(sum(1 for v in d.get("date", []) if h.date_format_label(v) != "YYYY-MM-DD"))
        cart_bad = 0
        for c in d.get("shopping_cart", []):
            try:
                h.parse_cart(c)
            except (ValueError, TypeError):
                cart_bad += 1
        bad[n] = num_bad + bool_bad + date_bad + cart_bad
    add("VAL-04", "types", "unparseable numbers, booleans, non-ISO dates, invalid cart JSON",
        bad, "0 in each", sum(bad.values()) == 0,
        "Values parse as their declared type; carts are JSON lists of {product, positive int quantity}.")
    prec = {}
    for n, d in outs.items():
        prec[n] = int(sum((d[c].map(decimals) > dp).sum() for c, dp in DECIMALS.items() if c in d.columns))
    add("VAL-05", "types", "money > 2 dp or distance > 4 dp", prec, "0 in each", sum(prec.values()) == 0,
        "Reconstructed values follow the required precision (spec 3.3).")

    # --- keys and row flow ---------------------------------------------------------
    for cid, n in [("VAL-06", "dirty"), ("VAL-07", "missing")]:
        d = outs[n]
        same = set(d.get("order_id", [])) == set(batches[n]["order_id"])
        add(cid, "keys", f"{n}: rows / unique IDs / ID set equals input",
            f"{len(d)} / {d['order_id'].nunique() if 'order_id' in d else 0} / {same}", "500 / 500 / True",
            len(d) == 500 and d["order_id"].is_unique and same,
            "All original order IDs retained exactly once; none added.")
    o = outs["outlier"]
    removed_log = set(audit.loc[audit["issue_type"] == "outlier_row", "record_key"])
    kept = set(o["order_id"])
    flow_ok = (o["order_id"].is_unique and kept <= set(batches["outlier"]["order_id"])
               and not (kept & removed_log) and kept | removed_log == set(batches["outlier"]["order_id"]))
    add("VAL-08", "keys", "outlier: retained + logged removals reconcile with the 500 input IDs",
        f"{len(kept)} retained + {len(removed_log)} removed = {len(kept | removed_log)}; overlap {len(kept & removed_log)}",
        "475 + 25 = 500; overlap 0", flow_ok,
        "Every input ID is either retained or logged as removed, never both or neither.")
    same_as_13 = removed_log == set(removed_ids)
    add("VAL-09", "keys", "removed IDs in the log equal the IDs flagged by the 1.3 rule",
        f"{len(removed_log & set(removed_ids))} of {len(removed_ids)} match", "all match", same_as_13,
        "The exported file and log reflect the OUT-02 decision, not a manual edit.")
    all_ids = pd.concat([d["order_id"] for d in outs.values()])
    id_pattern_ok = bool(all_ids.str.fullmatch(r"CORD\d{6}").all())
    add("VAL-10", "keys", "order IDs unique across the three outputs and well formed",
        f"{all_ids.nunique()} distinct of {len(all_ids)}; pattern ok {id_pattern_ok}",
        "all distinct; True", all_ids.is_unique and id_pattern_ok,
        "IDs are kept as strings (no lost leading zeros) and identify one order each.")

    # --- carts and current prices --------------------------------------------------
    pooled = pd.concat(outs.values(), ignore_index=True)
    products_out = h.cart_products([pooled])
    add("VAL-11", "carts/prices", "products in output carts all have an inferred price",
        f"{len(products_out)} products; unpriced {sorted(set(products_out) - set(UNIT_PRICES))}",
        "12 products; none unpriced", set(products_out) <= set(UNIT_PRICES) and len(products_out) == 12,
        "Cart contents are intact and fully covered by the 12 prices from PRICE-01.")
    refit, refit_diag = h.infer_prices(pooled, PRODUCTS)
    max_gap = max(abs(refit[p] - UNIT_PRICES[p]) for p in PRODUCTS)
    add("VAL-12", "carts/prices", "prices re-inferred from ALL cleaned rows equal PRICE-01 prices",
        f"rank {refit_diag['rank']}; max |difference| {max_gap:.2f} over {refit_diag['equations']} equations",
        "rank 12; 0.00", refit_diag["rank"] == 12 and max_gap < 0.005,
        "Repaired/imputed prices are consistent with the price vector; it is not an artefact of the outlier batch alone.")

    # --- business rules on the read-back files -------------------------------------
    rules = {n: h.rule_checks(d, warehouses_df, UNIT_PRICES, vader, SEASONAL_MODELS,
                              threshold=VADER_THRESHOLD, delivery_tol=DELIVERY_TOL)
             for n, d in outs.items()}
    def rule_fail(names):
        return {n: int((r[names] == False).sum().sum()) + int(r[names].isna().sum().sum()) for n, r in rules.items()}
    groups = [
        ("VAL-13", "calendar", "date parses, is YYYY-MM-DD, season = calendar season",
         ["date_parseable", "date_iso_format", "season_matches_date"],
         "Dates and seasons follow spec 3.3."),
        ("VAL-14", "location", "coords in Melbourne; warehouse valid and nearest; distance within 0.0001 km",
         ["coords_in_melbourne", "warehouse_valid_name", "warehouse_is_nearest", "distance_matches"],
         "Geography is internally consistent with the haversine rule (R = 6371 km)."),
        ("VAL-15", "happiness", "is_happy_customer equals the frozen-VADER rule; booleans valid",
         ["happy_matches_vader", "booleans_valid"],
         "Happiness flags reproduce the published rule on the reviews as supplied."),
        ("VAL-16", "arithmetic", "order_price = cart x prices; order_total = published formula (<= 0.01)",
         ["price_matches_cart", "total_matches_formula"],
         "Monetary fields agree with each other and with the carts."),
    ]
    for cid, area, check, names, meaning in groups:
        f = rule_fail(names)
        add(cid, area, check + " (failed or unevaluable rows)", f, "0 in each", sum(f.values()) == 0, meaning)

    # --- seasonal residuals of every output row ----------------------------------------
    model_ok = [(d["season"].isin(h.SEASONS)
                 & d["is_expedited_delivery"].map(h.is_valid_boolean_text)
                 & d["is_happy_customer"].map(h.is_valid_boolean_text)
                 & pd.to_numeric(d["delivery_charges"], errors="coerce").notna()
                 & pd.to_numeric(d["distance_to_nearest_warehouse"], errors="coerce").notna())
                for d in outs.values()]
    resid_all = pd.concat([h.delivery_residuals(d[m].reset_index(drop=True), SEASONAL_MODELS)
                           for d, m in zip(outs.values(), model_ok)])
    n_unscored = int(sum((~m).sum() for m in model_ok))
    add("VAL-17", "seasonal model", "max |delivery - MODEL-01 prediction| over all output rows (AUD); rows not scorable",
        f"{resid_all.abs().max():.4f}; {n_unscored}", f"<= {DELIVERY_TOL} (screening tol.); 0",
        resid_all.abs().max() <= DELIVERY_TOL and n_unscored == 0,
        "No retained, repaired or imputed charge departs from its seasonal relationship.")

    # --- preservation of originally valid information -----------------------------------
    diff = diff_against_input(outs)
    cell_diff = diff[diff["corrected_value"] != h.ROW_REMOVED_TOKEN]
    guaranteed_changed = int(cell_diff["field_name"].isin(GUARANTEED).sum())
    miss_obs_changed = int(((cell_diff["source_file"] == source_file["missing"])
                            & (cell_diff["original_value"] != h.MISSING_TOKEN)).sum())
    out_cells_changed = int((cell_diff["source_file"] == source_file["outlier"]).sum())
    dirty_multi = int(cell_diff[cell_diff["source_file"] == source_file["dirty"]]
                      .groupby("record_key").size().gt(1).sum())
    add("VAL-18", "preservation",
        "changed: guaranteed fields / observed missing-batch cells / retained outlier cells / dirty rows with >1 change",
        f"{guaranteed_changed} / {miss_obs_changed} / {out_cells_changed} / {dirty_multi}", "0 / 0 / 0 / 0",
        guaranteed_changed == miss_obs_changed == out_cells_changed == dirty_multi == 0,
        "Valid values are untouched: only diagnosed dirty fields and blank cells changed.")

    # --- audit log reconciliation ------------------------------------------------------
    key = h.AUDIT_COLUMNS[:6]
    merged = diff.merge(audit[key].drop_duplicates(), on=key, how="outer", indicator=True)
    only_diff = int((merged["_merge"] == "left_only").sum())
    only_log = int((merged["_merge"] == "right_only").sum())
    add("VAL-19", "audit reconciliation",
        "input/output differences vs audit rows (file, ID, field, issue, original, corrected)",
        f"{len(diff)} differences, {len(audit)} log rows; unlogged {only_diff}; logged but not in output {only_log}",
        "equal counts; 0 / 0", only_diff == 0 and only_log == 0 and len(diff) == len(audit),
        "The log is exactly what changed: no unlogged change, no fabricated or duplicate entry.")
    content_ok = (audit["confidence"].isin(list(h.CONFIDENCE_LEVELS)).all()
                  and audit["issue_type"].isin(h.ISSUE_TYPES).all()
                  and (audit[["method", "evidence"]] != "").all().all()
                  and audit["source_file"].isin(source_file.values()).all()
                  and not audit.duplicated(["source_file", "record_key", "field_name"]).any())
    unknown_ids = sorted({i for s in audit["evidence"] for i in ID_PATTERN.findall(s)} - set(EVIDENCE_INDEX))
    add("VAL-20", "audit content",
        "valid issue/confidence values, exact filenames, non-empty method/evidence, cited IDs exist",
        f"content ok {content_ok}; unknown evidence IDs {unknown_ids}", "True; []",
        content_ok and not unknown_ids,
        "Each row is traceable to a defined method and a notebook section.")
    return pd.DataFrame(res), rules, diff


val_core, val_rules, val_diff = validate_outputs(readback, audit_rb)

# Inputs must be unchanged after the whole run (we never write into DATA_DIR)
inputs_ok = {source_file[n]: h.sha256_file(p) == a2_manifest[source_file[n]]["sha256"] for n, p in INPUT_PATHS.items()}
val_core = pd.concat([val_core, pd.DataFrame([{
    "id": "VAL-21", "area": "reproducibility", "check": "input CSVs still match A2_manifest.json SHA-256 after the run",
    "observed": str(inputs_ok), "expected": "all True", "result": "PASS" if all(inputs_ok.values()) else "FAIL",
    "what a pass shows": "Raw inputs were read only; outputs went to OUTPUT_DIR."}])], ignore_index=True)

print("Rows read back:", {n: len(d) for n, d in readback.items()}, "| audit rows:", len(audit_rb))
print("Differences found by comparing inputs with outputs, by file and issue type:")
display(val_diff.groupby(["source_file", "issue_type"]).size().rename("differences").to_frame())

# %% [markdown]
# #### 2.2.2 Seasonal fit and residual behaviour of the retained data (evidence `VAL-22`)
# 
# `VAL-17` uses the `MODEL-01` models fitted before any cleaning. As an independent check, the four seasonal models are **refitted on the read-back outputs** (all 1,475 retained, repaired and imputed orders) with a fresh reproducible 80/20 split. If a repair or imputation had introduced a wrong charge, distance, season or flag, the held-out fit would degrade; and the retained outlier rows are re-scored with the 1.3 decision rule to confirm none would still be flagged.

# %%
# ---------------------------------------------------------------
# 2.2.2 Refit seasonal models on the read-back outputs (evidence VAL-22)
# ---------------------------------------------------------------
pooled_out = pd.concat(readback.values(), ignore_index=True)
val_models, val_fit, val_heldout = h.fit_seasonal_models(pooled_out, test_size=0.2, random_state=RANDOM_STATE)
val_fit = val_fit.set_index("season")
coef_cols = ["intercept", "coef_distance", "coef_expedited", "coef_happy"]
val_fit["max |coef - MODEL-01|"] = (val_fit[coef_cols] - model_results.set_index("season")[coef_cols]).abs().max(axis=1)
display(val_fit[["n_clean", "n_train", "n_test", "heldout_R2", "heldout_MAE",
                 "heldout_max_abs_resid", "max |coef - MODEL-01|"]].round(6))

# Re-apply the 1.3 decision rule (robust z > 3.5 within season) to the retained outlier rows
kept_frame = h.model_frame(readback["outlier"])
kept_frame["residual"] = h.delivery_residuals(readback["outlier"], SEASONAL_MODELS).to_numpy()
kept_z = pd.concat([pd.Series(robust_z(g["residual"].to_numpy())[0], index=g.index)
                    for _, g in kept_frame.groupby("season")])
print(f"Retained outlier-batch rows: {len(kept_frame)} | max |robust z| on retained rows = {kept_z.abs().max():.2f} "
      f"(rule flags > {ROBUST_Z_CUTOFF}) | max |residual| = {kept_frame['residual'].abs().max():.4f} AUD")

fit_ok = (val_fit["heldout_R2"] >= 0.99).all() and (kept_z.abs() <= ROBUST_Z_CUTOFF).all()
val_seasonal = pd.DataFrame([{
    "id": "VAL-22", "area": "seasonal model",
    "check": "refit on read-back outputs: held-out R2 per season; retained rows re-scored with OUT-02 rule",
    "observed": (f"min R2 {val_fit['heldout_R2'].min():.6f}; max MAE {val_fit['heldout_MAE'].max():.4f}; "
                 f"max retained |robust z| {kept_z.abs().max():.2f}"),
    "expected": f"R2 >= 0.99; |z| <= {ROBUST_Z_CUTOFF}", "result": "PASS" if fit_ok else "FAIL",
    "what a pass shows": "Cleaned data still support the seasonal relationship out of sample; no retained row is anomalous."}])

fig, axes = plt.subplots(1, 2, figsize=(14, 3.8))
for season in h.SEASONS:
    part = val_heldout[val_heldout["season"] == season]
    axes[0].scatter(part["predicted"], part["residual"], s=12, label=f"{season} (n_test={len(part)})")
axes[0].axhline(0, color="black", lw=0.8)
axes[0].set_xlabel("predicted charge (AUD)"); axes[0].set_ylabel("held-out residual (AUD)")
axes[0].set_title("Refit on cleaned outputs: held-out residuals"); axes[0].legend(fontsize=8)
all_resid = pd.concat([h.delivery_residuals(d, SEASONAL_MODELS).rename(n) for n, d in readback.items()], axis=1)
axes[1].hist([all_resid[c].dropna() for c in all_resid], bins=40, stacked=True, label=list(all_resid))
axes[1].set_xlabel("delivery_charges - MODEL-01 prediction (AUD)"); axes[1].set_ylabel("orders")
axes[1].set_title("Residuals of every output row against MODEL-01"); axes[1].legend(fontsize=8)
fig.suptitle("Figure 7 - Seasonal fit and residuals of the submitted data")
plt.tight_layout(); plt.show()

# Final validation table: every check with observed result, expectation and outcome
validation_table = pd.concat([val_core, val_seasonal], ignore_index=True)
with pd.option_context("display.max_colwidth", 95, "display.max_rows", 40):
    display(validation_table[["id", "area", "check", "observed", "expected", "result"]])
print("Checks:", len(validation_table), "| PASS:", int((validation_table["result"] == "PASS").sum()),
      "| FAIL:", int((validation_table["result"] == "FAIL").sum()))
with pd.option_context("display.max_colwidth", 120):
    display(validation_table[["id", "what a pass shows"]])

# %% [markdown]
# #### 2.2.3 Can the checks fail? Deliberately damaged copies (evidence `VAL-NEG`)
# 
# A table of PASS results is only convincing if the checks would have caught a mistake. Each test below damages an **in-memory copy** of the read-back data in one specific way that a careless workflow could produce, reruns `validate_outputs()` and lists which checks fail. Nothing here touches the submitted files. Rows are chosen as the first row of each file, which is a test fixture, not a repair rule.

# %%
# ---------------------------------------------------------------
# 2.2.3 Negative controls: damage a copy, re-run the checks (evidence VAL-NEG)
# ---------------------------------------------------------------
def damaged(change):
    outs = {n: d.copy() for n, d in readback.items()}
    audit = audit_rb.copy()
    outs, audit = change(outs, audit) or (outs, audit)
    return outs, audit

def set_cell(n, col, fn):
    def change(outs, audit):
        outs[n].at[0, col] = fn(outs[n].at[0, col])
        return outs, audit
    return change

first_removed = sorted(removed_ids)[0]
NEGATIVE_TESTS = [
    ("dirty: a valid season overwritten (unlogged)", set_cell("dirty", "season",
        lambda s: h.SEASONS[(h.SEASONS.index(s) + 1) % 4])),
    ("missing: order_price off by AUD 1.00", set_cell("missing", "order_price",
        lambda v: h.fmt_num(float(v) + 1, 2))),
    ("dirty: distance off by 0.0005 km", set_cell("dirty", "distance_to_nearest_warehouse",
        lambda v: h.fmt_num(float(v) + 0.0005, 4))),
    ("missing: happy flag flipped", set_cell("missing", "is_happy_customer",
        lambda v: h.bool_to_text(not h.boolean_to_int(v)))),
    ("missing: customer_id altered (no business rule can see this)", set_cell("missing", "customer_id",
        lambda v: v[:-1] + str((int(v[-1]) + 1) % 10))),
    ("missing: a recovered cell left blank", set_cell("missing", "season", lambda v: "")),
    ("dirty: one row dropped", lambda o, a: ({**o, "dirty": o["dirty"].iloc[1:].reset_index(drop=True)}, a)),
    ("dirty: two columns swapped", lambda o, a: ({**o, "dirty": o["dirty"][[h.OUTPUT_COLUMNS[1], h.OUTPUT_COLUMNS[0],
                                                                           *h.OUTPUT_COLUMNS[2:]]]}, a)),
    ("outlier: a removed row restored", lambda o, a: ({**o, "outlier": pd.concat(
        [o["outlier"], batches["outlier"][batches["outlier"]["order_id"] == first_removed]], ignore_index=True)}, a)),
    ("audit: one log row deleted", lambda o, a: (o, a.iloc[1:].reset_index(drop=True))),
    ("audit: a fabricated entry added", lambda o, a: (o, pd.concat([a, a.iloc[[0]].assign(record_key="CORD999999")],
                                                                   ignore_index=True))),
]

neg_rows = []
for label, change in NEGATIVE_TESTS:
    outs, audit = damaged(change)
    try:
        checks, _, _ = validate_outputs(outs, audit)
        failed = checks.loc[checks["result"] == "FAIL", "id"].tolist()
    except Exception as exc:                       # a structural break can stop a check outright
        failed = [f"error: {type(exc).__name__}"]
    neg_rows.append({"damage introduced": label, "checks that fail": ", ".join(failed) or "none",
                     "detected": bool(failed)})
negative_table = pd.DataFrame(neg_rows)
with pd.option_context("display.max_colwidth", 80):
    display(negative_table)
print("Damaged copies detected:", int(negative_table["detected"].sum()), "of", len(negative_table))

# %% [markdown]
# **Results.** All 22 read-back checks pass. By area:
# - **Structure and types (`VAL-01` to `VAL-05`).** All three CSVs have the exact 16-column schema with no index column, and the audit log has its 9 columns. There are no blanks, and every number, boolean, date and cart parses. Money uses at most 2 dp and distance at most 4 dp.
# - **Keys and row flow (`VAL-06` to `VAL-10`).** The dirty and missing outputs keep their 500 input IDs exactly. In the outlier batch, the 475 retained IDs plus the 25 IDs logged as removed make up the 500 input IDs, with no overlap, and the removed set is exactly the set the 1.3 rule flagged. All 1,475 IDs are distinct across the three outputs and still follow the `CORD` + 6 digits pattern, so they were read and written as strings.
# - **Carts and prices (`VAL-11`, `VAL-12`).** We re-inferred the price vector from all 1,475 cleaned rows, including the repaired and imputed prices. It equals the `PRICE-01` vector to the cent, even though that vector was fitted on the outlier batch only.
# - **Business rules (`VAL-13` to `VAL-16`).** Every row in every file passes the calendar, location, happiness and arithmetic rules, and no row is unevaluable.
# - **Seasonal fit and residuals (`VAL-17`, `VAL-22`, Figure 7).** The largest residual against `MODEL-01` across all output rows is 0.0061 AUD. Refitting the seasonal models on the read-back data gives a held-out R² of at least 0.999999 in every season (72 to 80 test orders each) and an MAE of at most 0.0026 AUD. Every coefficient is within 0.0008 of `MODEL-01`. Re-scoring the 475 retained outlier-batch orders with the 1.3 rule gives a maximum |robust z| of 1.88, against a cut-off of 3.5.
# - **Preservation (`VAL-18`).** None of the guaranteed fields changed. No observed missing-batch cell and no retained outlier-batch cell changed, and no dirty row changed in more than one field.
# - **Audit log (`VAL-19`, `VAL-20`).** Comparing the inputs with the outputs gives 187 differences. They match the 187 log rows exactly on file, ID, field, issue type, original value and corrected value: nothing is unlogged, and nothing is logged that did not happen.
# - **Inputs (`VAL-21`).** The raw CSVs still match their manifest checksums after the run.
# 
# **The checks can fail (`VAL-NEG`).** All 11 damaged copies are detected, each by the check written for that kind of defect, and most also by the audit reconciliation. Two cases show why the checks have to be used together:
# - Changing a `customer_id` breaks no business rule, so it is caught only by the preservation and reconciliation checks.
# - Swapping two columns leaves every value intact, so it is caught only by the schema check.
# 
# **Spec coverage.**
# 
# | Spec validation requirement | Checks |
# |---|---|
# | exact schema and column order, parseable values, required completeness | `VAL-01` to `VAL-05` |
# | unique, preserved order IDs; 500 dirty and 500 missing rows; reconciled removed/retained outlier IDs | `VAL-06` to `VAL-10` |
# | valid shopping-cart structure and identified current prices | `VAL-04`, `VAL-11`, `VAL-12` |
# | calendar, warehouse, location, happiness and arithmetic relationships | `VAL-13` to `VAL-16` |
# | seasonal fit and residual behaviour of retained orders | `VAL-17`, `VAL-22`, Figure 7 |
# | preservation of originally valid information | `VAL-18` (and `DIRTY-03`, `MISS-03`, `OUT-04` in Task 1) |
# | agreement between input/output differences and the audit log | `VAL-19`, `VAL-20` |
# 
# **What these checks cannot show.** Passing them shows the outputs are structurally correct, internally consistent with every published rule and exactly as logged. It cannot prove that a value equals the reference answer when another value would also satisfy every rule. The two places where that matters are:
# - **The expedited flag.** It is chosen through the model. The margins (residual under 0.004 AUD for the chosen flag, about 10 AUD for the other, see `DIRTY-03k` and `MISS-03h`) make an error very unlikely, but this is model evidence, not a published formula.
# - **Very small charge errors.** A charge error of a few cents would look like rounding noise to any residual check (`OUT-03`).
# 
# The checks also rely on our inferred prices and seasonal models. `VAL-12` and `VAL-22` re-derive both from the outputs, which reduces the circularity but is still not an external reference. No unresolved issue was found. The checks only read the files, and nothing was edited to make a check pass.

# %% [markdown]
# ## Task 3 - Customer profiling and transformation (3 marks)
# 
# **Purpose.** Prepare numeric customer-profile attributes for a *possible future* distance-based exploratory segmentation (for example k-means or hierarchical clustering on Euclidean distance), comparing customers by activity, spending and delivery geography. No clustering model is fitted here. The question is narrower: on their original scales, would one attribute dominate a distance between two customers, and which treatment gives each attribute a fair, interpretable say?
# 
# Everything in this task works on a separate analysis copy. The three cleaned CSVs and `audit_log.csv` are not modified, and none of the scaled or transformed values below is written to disk or logged as a cleansing change.
# 
# ### 3.1 Build the customer-level analysis copy (evidence `T3-01`)

# %%
# ---------------------------------------------------------------
# 3.1 Customer-level analysis copy from the three SUBMITTED CSVs (evidence T3-01)
# ---------------------------------------------------------------
# Read the files as submitted (same as 2.2) and keep batch identity in a separate column
t3_orders = pd.concat([h.read_raw_csv(path).assign(source_batch=name)
                       for name, path in OUTPUT_FILES.items()], ignore_index=True)
t3_orders["order_total"] = t3_orders["order_total"].astype(float)
t3_orders["distance_to_nearest_warehouse"] = t3_orders["distance_to_nearest_warehouse"].astype(float)

counts = t3_orders.groupby("source_batch", sort=False).agg(
    input_rows=("order_id", "size"), distinct_orders=("order_id", "nunique"),
    distinct_customers=("customer_id", "nunique"))
counts.loc["combined"] = [len(t3_orders), t3_orders["order_id"].nunique(), t3_orders["customer_id"].nunique()]
display(counts)
assert t3_orders["order_id"].is_unique, "an order appears in more than one cleaned batch"

# How customers spread across batches, and what the removed outliers did to the sample
batches_per_customer = t3_orders.groupby("customer_id")["source_batch"].nunique().value_counts().sort_index()
print("Customers by number of batches they appear in:", batches_per_customer.to_dict())
removed_cust = batches["outlier"].loc[batches["outlier"]["order_id"].isin(removed_ids), "customer_id"]
print(f"Removed outlier orders: {len(removed_ids)} from {removed_cust.nunique()} customers; "
      f"customers whose every A2 order was removed (absent from the profiles): "
      f"{int((~removed_cust.isin(t3_orders['customer_id'])).sum())}")
print("Validation failures carried into this analysis (2.2):",
      int((validation_table["result"] == "FAIL").sum()))

# Aggregate to one row per customer_id (IDs are the index and are never transformed)
SELECTED = ["order_count", "mean_order_value", "mean_delivery_distance"]
profiles = t3_orders.groupby("customer_id").agg(
    order_count=("order_id", "nunique"),
    mean_order_value=("order_total", "mean"),
    mean_delivery_distance=("distance_to_nearest_warehouse", "mean"),
)[SELECTED]
print(f"\nCustomer profiles: {len(profiles)} rows x {profiles.shape[1]} attributes (grain = customer_id)")
display(profiles.head())

# Why total_paid is NOT selected: it is algebraically count x mean
total_paid = t3_orders.groupby("customer_id")["order_total"].sum()
identity_gap = (total_paid - profiles["order_count"] * profiles["mean_order_value"]).abs().max()
print(f"max |total_paid - order_count x mean_order_value| = {identity_gap:.2e} AUD")
display(pd.DataFrame({"total_paid vs": ["order_count", "mean_order_value"],
                      "Pearson r": [total_paid.corr(profiles["order_count"]), total_paid.corr(profiles["mean_order_value"])],
                      "Spearman rho": [total_paid.corr(profiles["order_count"], method="spearman"),
                                       total_paid.corr(profiles["mean_order_value"], method="spearman")]}).round(3))

# Customers whose orders have more than one delivery distance (affects what the mean distance means)
dist_per_customer = t3_orders.groupby("customer_id")["distance_to_nearest_warehouse"].nunique()
print("Customers with orders at more than one distance:", int((dist_per_customer > 1).sum()), "of", len(profiles))

# %% [markdown]
# **The retained sample.**
# - **Counts.** The analysis copy is read from the three submitted files: 500 dirty rows, 500 missing rows and 475 outlier rows. The 25 removed outlier orders are *not* restored. That gives 1,475 distinct orders from 465 customers.
# - **Customers span batches.** 124 customers appear in one batch, 210 in two and 131 in all three, so profiles must be aggregated across batches. `source_batch` is kept for traceability but is not used as a feature.
# - **Effect of the outlier removal.** The 25 removed orders belong to 25 different customers. Three of them have no other retained A2 order and so do not appear in the profiles. The other 22 have one order fewer than they placed, and their means are based on what remains.
# - **Validation carried in.** No validation failure from 2.2 carries into this analysis.
# - **What a profile is.** These profiles describe a sample of 2019 A2 orders. They are not complete customer histories or lifetime value: `order_count` means "orders in these three extracts", and A1 orders are not appended.
# 
# **Attribute selection.** We use three attributes, one per dimension the purpose names, and the grain is one row per `customer_id`. IDs stay as the index and are never transformed.
# 
# | Dimension | Attribute | Unit | Definition over retained orders |
# |---|---|---|---|
# | activity | `order_count` | orders | count of distinct `order_id` |
# | spending | `mean_order_value` | AUD | mean of `order_total` (discounted item price plus delivery; not profit or merchandise revenue) |
# | geography | `mean_delivery_distance` | km | mean of `distance_to_nearest_warehouse` |
# 
# **Why not `total_paid`.**
# - **It is exactly count x mean.** `total_paid` equals `order_count` x `mean_order_value` (largest gap 3.6e-12 AUD) and correlates 0.76 with `order_count`.
# - **It would count spending twice.** Adding it to both of the others would put the same spending information into a Euclidean distance twice, so the combination of "many orders and high spend" would get a double say.
# - **Keeping count and mean apart works.** With count and mean kept separate, activity and spending enter as two independent dimensions; 3.2 shows they are essentially uncorrelated.
# 
# **Geography is not blurred by averaging.** Each customer has a single distance across all their orders (none of the 465 varies). The mean distance is therefore that customer's actual distance to their nearest warehouse.

# %% [markdown]
# ### 3.2 Original scales, distributions and relationships (evidence `T3-02`)
# 
# `profiles` is kept unchanged as the untransformed baseline; every later comparison works on copies.

# %%
# ---------------------------------------------------------------
# 3.2 Baseline: units, scales, distributions, relationships (evidence T3-02)
# ---------------------------------------------------------------
baseline = profiles.copy()                       # untransformed reference, never modified
UNITS = {"order_count": "orders", "mean_order_value": "AUD", "mean_delivery_distance": "km"}

def profile_summary(df):
    q = df.quantile([0.25, 0.5, 0.75])
    out = pd.DataFrame({
        "min": df.min(), "Q1": q.loc[0.25], "median": q.loc[0.5], "Q3": q.loc[0.75], "max": df.max(),
        "mean": df.mean(), "sd": df.std(ddof=0), "IQR": q.loc[0.75] - q.loc[0.25],
        "skew": df.skew(), "distinct values": df.nunique(),
    })
    iqr = out["IQR"]
    out["beyond 1.5 IQR"] = [int(((df[c] < out.at[c, "Q1"] - 1.5 * iqr[c]) | (df[c] > out.at[c, "Q3"] + 1.5 * iqr[c])).sum())
                             for c in df.columns]
    return out

base_summary = profile_summary(baseline)
base_summary.insert(0, "unit", pd.Series(UNITS))
display(base_summary.round(3))

def variance_share(df):
    """Share of the mean squared Euclidean distance between customers contributed by each attribute.
    For Euclidean distance, mean over pairs of (x_i - x_j)^2 = 2 x variance, so shares = var_k / sum(var)."""
    v = df.var(ddof=0)
    return (v / v.sum())

print("Share of squared Euclidean distance contributed by each attribute on ORIGINAL scales (%):")
display(variance_share(baseline).mul(100).rename("share_%").to_frame().round(6))

print("Correlation between selected attributes (Pearson / Spearman):")
display(pd.concat({"Pearson": baseline.corr(), "Spearman": baseline.corr(method="spearman")}, axis=1).round(3))

fig, axes = plt.subplots(2, 3, figsize=(15, 7.4))
for ax, col in zip(axes[0], SELECTED):
    if col == "order_count":
        vc = baseline[col].value_counts().sort_index()
        ax.bar(vc.index, vc.values)
    else:
        ax.hist(baseline[col], bins=30)
    ax.axvline(baseline[col].median(), color="black", ls="--", lw=1, label="median")
    ax.set_title(f"{col} ({UNITS[col]}), skew {baseline[col].skew():.2f}")
    ax.set_ylabel("customers"); ax.legend(fontsize=8)
pairs = [("order_count", "mean_order_value"), ("order_count", "mean_delivery_distance"),
         ("mean_order_value", "mean_delivery_distance")]
for ax, (a, b) in zip(axes[1], pairs):
    ax.scatter(baseline[a], baseline[b], s=10, alpha=0.5)
    ax.set_xlabel(f"{a} ({UNITS[a]})"); ax.set_ylabel(f"{b} ({UNITS[b]})")
    ax.set_title(f"Spearman {baseline[a].corr(baseline[b], method='spearman'):.2f}")
fig.suptitle("Figure 8 - Original distributions (top) and pairwise relationships (bottom) of the 465 customer profiles")
plt.tight_layout(); plt.show()

# %% [markdown]
# **Scales and distributions on the original values (Figure 8).**
# - **`order_count`**: whole numbers from 1 to 9 orders (median 3, sd 1.67), with only 9 distinct values. It is right-skewed (0.83), and 7 customers with 8 or 9 orders lie beyond the 1.5 IQR fence.
# - **`mean_order_value`**: from AUD 227 to AUD 12,484 (median 3,692, sd 2,086). It has the heaviest right tail (skew 1.07), with 21 customers above the upper fence. These are valid customers who buy multi-unit carts of the expensive products (1.0.4, 1.0.5), not errors.
# - **`mean_delivery_distance`**: from 0.13 to 10.05 km (sd 2.27), mildly *left*-skewed (-0.27), with no customer beyond the fences. Its range is bounded by where Melbourne customers live relative to the three warehouses.
# 
# **Units would dominate a distance.** The standard deviations differ by three orders of magnitude (2,086 AUD against 1.7 orders and 2.3 km). On the original scales `mean_order_value` supplies 99.9998% of the squared Euclidean distance between customers. A "nearest customer" would simply be the customer with the closest average spend, and activity and geography would be ignored. That outcome comes from the choice of units (AUD rather than thousands of AUD, orders, km), not from the data, so the purpose needs some form of scaling.
# 
# **Relationships.** The three attributes are almost uncorrelated: |Pearson| is at most 0.074 and |Spearman| at most 0.080, and the scatterplots show no structure. So each attribute carries its own information, none is redundant, and giving them equal weight does not double-count anything. The skew in spending and the discreteness of the counts matter for the nonlinear comparison in 3.4. The mild, bounded skew of distance does not obviously need treatment.

# %% [markdown]
# ### 3.3 Compare standardisation and min-max scaling (evidence `T3-03`)
# 
# Both scalers are fitted on all 465 profiles (no predictive model is evaluated, so there is no train/test leakage to avoid). Their effect is judged by what a distance-based method would actually see: the spread each attribute ends up with (which acts as its implicit weight in Euclidean distance), how extremes are placed, and whether the resulting customer-to-customer distances and nearest neighbours change.

# %%
# ---------------------------------------------------------------
# 3.3 z-score vs min-max on the three attributes (evidence T3-03)
# ---------------------------------------------------------------
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import pairwise_distances

# Domain guard: a constant attribute would make both scalers divide by zero
assert (baseline.std(ddof=0) > 0).all() and (baseline.max() > baseline.min()).all(), "constant attribute"

scaled = {
    "original": baseline,
    "z-score": pd.DataFrame(StandardScaler().fit_transform(baseline), index=baseline.index, columns=SELECTED),
    "min-max": pd.DataFrame(MinMaxScaler().fit_transform(baseline), index=baseline.index, columns=SELECTED),
}

# (a) Location, spread and range after each scaler
rows = []
for method, df in scaled.items():
    s = profile_summary(df)
    for col in SELECTED:
        rows.append({"method": method, "attribute": col, "min": s.at[col, "min"], "median": s.at[col, "median"],
                     "max": s.at[col, "max"], "sd": s.at[col, "sd"], "IQR": s.at[col, "IQR"],
                     "skew": s.at[col, "skew"],
                     "distance share": variance_share(df)[col]})
scale_compare = pd.DataFrame(rows).set_index(["method", "attribute"])
display(scale_compare.round(4))

# (b) What the distances look like: pairwise Euclidean distances and nearest neighbours
iu = np.triu_indices(len(baseline), k=1)
pair_d = {m: pairwise_distances(df.to_numpy())[iu] for m, df in scaled.items()}
def nearest(df):
    d = pairwise_distances(df.to_numpy()); np.fill_diagonal(d, np.inf)
    return d.argmin(axis=1)
nn = {m: nearest(df) for m, df in scaled.items()}
dist_compare = pd.DataFrame([{
    "comparison": f"{a} vs {b}",
    "Spearman rho of all pairwise distances": pd.Series(pair_d[a]).corr(pd.Series(pair_d[b]), method="spearman"),
    "customers with the same nearest neighbour": float((nn[a] == nn[b]).mean()),
} for a, b in [("original", "z-score"), ("original", "min-max"), ("z-score", "min-max")]])
display(dist_compare.round(3))

# (c) Which single attribute explains the ordering of distances under each scheme?
expl = pd.DataFrame({m: {c: pd.Series(pair_d[m]).corr(pd.Series(np.abs(
            df[c].to_numpy()[:, None] - df[c].to_numpy()[None, :])[iu]), method="spearman")
        for c in SELECTED} for m, df in scaled.items()}).T
print("Spearman rho between overall pairwise distance and the gap on each single attribute:")
display(expl.round(3))

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
for ax, method in zip(axes, ["z-score", "min-max"]):
    ax.boxplot([scaled[method][c] for c in SELECTED], tick_labels=SELECTED, whis=1.5)
    ax.set_title(f"{method}: spread each attribute brings to a distance")
    ax.axhline(0, color="grey", lw=0.6)
fig.suptitle("Figure 9 - The same three attributes after z-score and min-max scaling")
plt.tight_layout(); plt.show()

# %% [markdown]
# **Both scalers remove the unit problem.**
# - **The original distances were mostly spend.** Pairwise distances on the original values have a Spearman correlation of 1.000 with the gap in mean order value alone, and only 0.015 and -0.031 with the gaps in count and distance.
# - **After scaling, all three attributes count.** Each attribute's gap correlates about 0.5 with the overall distance under z-scores, and between 0.37 and 0.60 under min-max.
# - **Most neighbours change.** Only 4% of customers keep the nearest neighbour they had on the original scales.
# - **There is nothing to guard against here.** No attribute is constant, so neither scaler divides by zero.
# 
# **Where they differ: the implicit weights.**
# - **z-score** gives every attribute an sd of 1, so each contributes exactly one third of the squared distance. Extremes stay visible as large values (maximum z of 4.06 for spend and 3.50 for count).
# - **min-max** maps every attribute to [0, 1], but the spread *inside* that interval differs: sd 0.21 for count, 0.17 for spend and 0.23 for distance. The effective weights are therefore 34.8% for count, 23.2% for spend and 42.0% for distance.
#   - Spending gets the least weight because a few large customers stretch its range: the median customer sits at 0.28, and the middle half of customers occupies only 0.19 of the interval (Figure 9).
#   - Distance has no extreme values, so it gets the most weight.
#   - Spending's weight is effectively set by the single largest customer (AUD 12,484). One new extreme customer would compress everyone else's spending values and quietly reduce the weight of spending.
# - **Neither scaler changes shape.** Both are linear, so skewness and the order of customers are unchanged; the tails remain and are examined in 3.4.
# 
# **How much it matters.** The two schemes agree closely overall: the Spearman correlation between their pairwise distances is 0.985, and 89% of customers keep the same nearest neighbour. The difference lies at the margin, where 11% of customers change nearest neighbour because min-max under-weights spending.
# 
# **Preference: standardisation.**
# - **Equal, explicit weights.** z-score weights are equal by design and do not depend on whoever happens to be the most extreme customer in the sample.
# - **Interpretable values.** A z-value is a number of standard deviations from the average customer.
# - **What min-max offers instead.** Its bounded "position in the observed range" is easy to read, but its weights are implicit and sensitive to the extremes.

# %% [markdown]
# ### 3.4 Compare an applicable nonlinear transformation (evidence `T3-04`)
# 
# Candidates are judged on their domain requirements and on what they do *for distance-based comparison*, not on whether they make a histogram look normal. Every transformed attribute is then standardised so its effect can be compared on a common scale; the order is **nonlinear transformation first, then scaling** (scaling first would put negative values into the log/sqrt domain and change the shape the transformation acts on).

# %%
# ---------------------------------------------------------------
# 3.4 Nonlinear transformations vs original values (evidence T3-04)
# ---------------------------------------------------------------
NONLINEAR = {   # attribute -> {name: (function, domain requirement)}
    "mean_order_value": {"none": (lambda x: x, "any"), "sqrt": (np.sqrt, "x >= 0"), "log": (np.log, "x > 0")},
    "order_count": {"none": (lambda x: x, "any"), "sqrt": (np.sqrt, "x >= 0"), "log1p": (np.log1p, "x > -1")},
    "mean_delivery_distance": {"none": (lambda x: x, "any"), "sqrt": (np.sqrt, "x >= 0"), "log": (np.log, "x > 0")},
}
DOMAIN_OK = {"any": lambda x: True, "x >= 0": lambda x: (x >= 0).all(),
             "x > 0": lambda x: (x > 0).all(), "x > -1": lambda x: (x > -1).all()}

def tail_influence(z, share=0.05):
    """For one attribute: the fraction of its total pairwise squared distance that comes from
    pairs involving the `share` of customers furthest from the median, and the fraction of
    all pairs those customers take part in (what their share would be if they were typical)."""
    z = np.asarray(z); n = len(z)
    k = max(1, int(round(share * n)))
    extreme = np.zeros(n, bool); extreme[np.argsort(-np.abs(z - np.median(z)))[:k]] = True
    sq = (z[:, None] - z[None, :]) ** 2
    pairs_with_extreme = extreme[:, None] | extreme[None, :]
    return sq[pairs_with_extreme].sum() / sq.sum(), pairs_with_extreme.mean()

nl_rows, nl_values = [], {}
for col, options in NONLINEAR.items():
    x = baseline[col].to_numpy(dtype=float)
    for name, (fn, domain) in options.items():
        ok = bool(DOMAIN_OK[domain](x))
        t = fn(x)
        z = (t - t.mean()) / t.std()
        infl, fair = tail_influence(z)
        nl_values[(col, name)] = z
        nl_rows.append({"attribute": col, "transform": name, "domain": domain, "domain satisfied": ok,
                        "min input": x.min(), "skew": pd.Series(t).skew(),
                        "max |z|": np.abs(z).max(), "customers |z| > 3": int((np.abs(z) > 3).sum()),
                        "distance share of most extreme 5%": infl})
nl_table = pd.DataFrame(nl_rows).set_index(["attribute", "transform"])
display(nl_table.round(3))
print(f"The most extreme 5% of customers take part in {fair:.1%} of all customer pairs, "
      "so a share near that value means they are no more influential than typical customers.")

# What one unit means on each scale for mean_order_value: absolute vs relative differences
mov = baseline["mean_order_value"]
examples = pd.DataFrame({"customer A (AUD)": [500, 2000, 8000], "customer B (AUD)": [1000, 2500, 8500]})
examples["AUD gap"] = examples["customer B (AUD)"] - examples["customer A (AUD)"]
for name, fn in [("sqrt", np.sqrt), ("log", np.log)]:
    sd = fn(mov).std(ddof=0)
    examples[f"{name} gap in sd units"] = (fn(examples["customer B (AUD)"]) - fn(examples["customer A (AUD)"])) / sd
examples["original gap in sd units"] = examples["AUD gap"] / mov.std(ddof=0)
print("How the same AUD gap is weighted at different spending levels (after standardising):")
display(examples.round(3))

fig, axes = plt.subplots(2, 3, figsize=(15, 7))
for row, col in enumerate(["mean_order_value", "mean_delivery_distance"]):
    for ax, name in zip(axes[row], NONLINEAR[col]):
        z = nl_values[(col, name)]
        ax.hist(z, bins=30)
        ax.set_title(f"{col}: {name} then z  (skew {pd.Series(z).skew():.2f})", fontsize=10)
        ax.set_xlim(-5.6, 4.6)
axes[0][0].set_ylabel("customers"); axes[1][0].set_ylabel("customers")
fig.suptitle("Figure 10 - Nonlinear transformation then standardisation, compared with standardised original values")
plt.tight_layout(); plt.show()

# %% [markdown]
# **Domains.** Every candidate is applicable to every attribute here:
# - the smallest mean order value is AUD 227 and the smallest distance is 0.134 km, so `log` (x > 0) and `sqrt` (x >= 0) are both defined;
# - counts start at 1, so `log1p` (x > -1) is defined.
# 
# There are no zeros or constant values to handle. Being defined is not the same as being suitable, though: `log` of a distance close to 0 km sends that customer to a large negative value.
# 
# **`mean_order_value` (main comparison, Figure 10 top).** The table compares each option after standardisation.
# - **Original:** skew 1.07, maximum |z| 4.06, and 6 customers with |z| > 3. The 5% of customers furthest from the median take part in 9.6% of customer pairs but produce **43.8%** of this attribute's squared distance, so a handful of big spenders shapes everyone's spending distances.
# - **Square root:** skew 0.21, maximum |z| 3.10, and one customer with |z| > 3. The extreme 5% produce 33.7% of the squared distance. The high-spend tail is pulled in, but those customers are still the most distant on this attribute, and the order of customers is unchanged.
# - **Log:** over-corrects. Skew becomes -0.94, maximum |z| rises to 4.69, and 7 customers now have |z| > 3. These are the *smallest* spenders, with mean order values from AUD 227 to 596. The extreme 5% produce 43.1%, no better than the original.
# - **What a gap means.** The worked example shows the trade-off. A AUD 500 gap counts as 0.24 sd everywhere on the original scale. On the log scale the same gap counts 1.19 sd between AUD 500 and 1,000 but only 0.10 sd between AUD 8,000 and 8,500, twelve times less. Log treats spending as a ratio, which here makes differences among small spenders dominate. The square root compresses more moderately (0.57 against 0.17 sd).
# 
# **`order_count`.**
# - **What the transformations do.** `sqrt` and `log1p` reduce its skew (to 0.21 and -0.06) and the share of squared distance produced by the extreme 5% (0.28 and 0.21, against 0.38).
# - **Why the original is still preferred.** Count has only 9 integer values and a short tail: 3 customers have |z| > 3, at most 3.5. Both transformations would make going from 1 to 2 orders count far more than going from 8 to 9. That emphasis may suit a "one-off versus repeat buyer" question, but it is not needed to stop a few customers dominating. The original keeps the simple reading "1 sd = 1.67 orders".
# 
# **`mean_delivery_distance` (Figure 10 bottom).**
# - **The data.** Distance is already well behaved: mildly left-skewed, bounded between 0 and 10 km, and with nobody beyond the fences.
# - **The transformations make it worse.** `sqrt` and `log` push the skew to -0.89 and -1.93 and turn customers who live very close to a warehouse into extremes: 2 and 11 customers with |z| > 3, and an extreme-5% share of 0.37 and 0.55, against 0.26 for the original.
# - **The lesson.** A nonlinear transformation can hurt as well as help, and a skewed attribute does not automatically need one.
# 
# **Order of operations.** Wherever a nonlinear transformation is used, it is applied **first** to the original positive values and standardisation **second**. Scaling first would create zero and negative values that log and square root cannot take, and would change the shape the transformation acts on.

# %% [markdown]
# ### 3.5 Recommendations, boundaries and limitations (evidence `T3-05`)

# %%
# ---------------------------------------------------------------
# 3.5 Recommended feature set vs the alternatives (evidence T3-05)
# ---------------------------------------------------------------
RECOMMENDED = {           # attribute -> (nonlinear step, label); z-score standardisation is applied AFTER it
    "order_count": (lambda x: x, "none"),
    "mean_order_value": (np.sqrt, "square root"),
    "mean_delivery_distance": (lambda x: x, "none"),
}
print("Recommended pipeline per attribute:",
      {c: f"{label} -> z-score" for c, (_, label) in RECOMMENDED.items()})
recommended = pd.DataFrame({c: fn(baseline[c].astype(float)) for c, (fn, _) in RECOMMENDED.items()})
recommended = pd.DataFrame(StandardScaler().fit_transform(recommended), index=baseline.index, columns=SELECTED)

alternatives = {"original (no treatment)": baseline, "z-score only": scaled["z-score"],
                "min-max only": scaled["min-max"], "recommended": recommended}
alt_rows = []
for name, df in alternatives.items():
    share = variance_share(df)
    d = pairwise_distances(df.to_numpy())[iu]
    alt_rows.append({"feature set": name,
                     **{f"share {c}": share[c] for c in SELECTED},
                     "rho vs z-score distances": pd.Series(d).corr(pd.Series(pair_d["z-score"]), method="spearman"),
                     "same nearest neighbour as z-score": float((nearest(df) == nn["z-score"]).mean())})
display(pd.DataFrame(alt_rows).set_index("feature set").round(3))

# %% [markdown]
# | Attribute | Methods compared | Observed effect / evidence reference | Recommended treatment (nonlinear; scaling; order) | Justification / limitation |
# |---|---|---|---|---|
# | `order_count` | original; z-score; min-max; `sqrt`; `log1p` | Short integer range 1 to 9, skew 0.83, 3 customers with \|z\| > 3 (`T3-02`); z-score gives equal weight, while min-max gives 34.8% (`T3-03`); `log1p` cuts the extreme-5% share from 0.38 to 0.21 but stretches 1 to 2 orders relative to 8 to 9 (`T3-04`) | **No nonlinear transformation; z-score standardisation** | Scaling is required because orders, AUD and km are not comparable. The tail is short, so a transformation is not needed, and z-units stay readable (1 sd = 1.67 orders). *Limitation:* counts reflect the retained A2 sample only (22 customers lost an order to outlier removal). `sqrt` is a reasonable alternative if one-off versus repeat buyers should be emphasised. |
# | `mean_order_value` | original; z-score; min-max; `sqrt`; `log` | It supplies 99.9998% of raw squared distance (`T3-02`); min-max under-weights it at 23.2% (`T3-03`); `sqrt` reduces skew from 1.07 to 0.21, maximum \|z\| from 4.06 to 3.10 and the extreme-5% share from 0.44 to 0.34, while `log` over-corrects (skew -0.94, 7 low spenders with \|z\| > 3) (`T3-04`) | **Square root first, then z-score standardisation** | This reduces the leverage of the 21 high-value customers beyond the fence without turning small spenders into extremes, and it keeps customer order. *Limitation:* the units become square-root dollars, so segments should be described with original AUD values. The attribute includes delivery and coupon effects and is not merchandise revenue or profit. "No nonlinear; z-score" is a defensible simpler alternative: it gives the same nearest neighbour for 92% of customers. |
# | `mean_delivery_distance` | original; z-score; min-max; `sqrt`; `log` | Bounded 0.13 to 10.05 km, mild left skew (-0.27), no customer beyond the fences (`T3-02`); min-max gives it the largest weight at 42.0% (`T3-03`); `sqrt` and `log` push the skew to -0.89 and -1.93 and create 2 and 11 extremes among near-warehouse customers (`T3-04`) | **No nonlinear transformation; z-score standardisation** | The shape is already suitable, and standardisation puts km on the same footing as count and spend. *Limitation:* it is the straight-line distance to the *nearest* warehouse, not a location. Two customers the same distance from different warehouses look identical, so geography is reduced to one number. |
# 
# **Effects of the recommended set (table above).**
# - **Relative distances.** On the original scales, spend supplies 99.9998% of every distance. Under the recommended treatment each attribute contributes exactly one third.
# - **Close to plain z-scores.** The recommended distances correlate 0.982 with plain z-score distances, and 92% of customers keep the same nearest neighbour. The square root only adjusts the high-spend end, which is how it is meant to work.
# - **Extreme observations.** The extremes are valid customers, so they are kept, not removed or capped: 1.3 removed delivery-charge *errors*, not large orders. The square root reduces their leverage, and z-scores still show them as the most distant customers.
# - **Interpretability.** Profiles should be fitted on transformed values but described in original units: orders, AUD and km.
# - **Redundancy.** `total_paid` is excluded because it is count x mean. The three chosen attributes are almost uncorrelated, so equal weights do not double-count information.
# 
# **Boundaries.**
# - **Equal weights are a choice.** They are a neutral starting point for exploration, not a finding. Someone who values geography more could weight it explicitly.
# - **No claim about clusters.** Nothing here shows that meaningful customer clusters exist, or how many there are. The comparison only shows what each treatment does to customer-to-customer distances.
# - **Reusing the scaling.** The scaling parameters (means, sds) and the square root were derived from these 465 customers. A later analysis should store and reapply them to new customers, or, if a model is evaluated on held-out data, fit them on the training split only.
# - **Sample, not history.** The profiles describe the retained A2 sample: 3 customers are absent and 22 have one order fewer, and counts are small. They are not lifetime value.
# - **Kept in the notebook only.** None of these transformed values is written to the cleaned CSVs or logged in `audit_log.csv`.

# %% [markdown]
# ## Final reproducibility and submission check
# 
# This run was started from a restarted kernel and executed top to bottom (Restart and Run All); execution counts are sequential. The cell below confirms that the run itself produced the four submitted files, that they are the files validated in 2.2, and that the raw inputs were not modified. It is a submission check, not an additional analysis.

# %%
# ---------------------------------------------------------------
# Final reproducibility check: what this run wrote, and that inputs are untouched
# ---------------------------------------------------------------
submitted = {**OUTPUT_FILES, "audit": AUDIT_OUTPUT}
final_files = pd.DataFrame([{
    "file": Path(p).name,
    "rows": len(h.read_raw_csv(p)),
    "columns": h.read_raw_csv(p).shape[1],
    "bytes": Path(p).stat().st_size,
    "sha256 (first 16)": h.sha256_file(p)[:16],
} for p in submitted.values()])
display(final_files)

print("Validation (2.2): checks", len(validation_table), "| PASS", int((validation_table["result"] == "PASS").sum()),
      "| FAIL", int((validation_table["result"] == "FAIL").sum()),
      "| damaged copies detected", f"{int(negative_table['detected'].sum())}/{len(negative_table)}")
print("Raw inputs unchanged (A2_manifest.json SHA-256):",
      all(h.sha256_file(p) == a2_manifest[source_file[n]]["sha256"] for n, p in INPUT_PATHS.items()))
print("Audit rows by issue type:", audit_rb["issue_type"].value_counts().to_dict())
print("Customer profiles built in Task 3:", len(profiles), "| transformed values written to disk: none")


# %% [markdown]
# **Result.** The run wrote exactly the four required files: `Group018_dirty_clean.csv` (500 rows), `Group018_missing_clean.csv` (500 rows), `Group018_outlier_clean.csv` (475 rows) and `audit_log.csv` (187 rows), each with the specified columns. All 22 read-back checks pass, all 11 damaged copies are detected, and the raw inputs still match their manifest checksums. Task 3 values exist only in this notebook.
# 
# **Submission contents** (`Group018_A2_submission/`): the three cleaned CSVs, `audit_log.csv`, this executed notebook, `Group018_solution.py` (exported from this notebook), the imported helper module `Group018_helpers.py`, `requirements.txt`, the signed `Group018_AI_declaration.pdf`, and `AI_records/` with the complete chat export(s) and `Group018_AI_index.pdf`. Raw inputs, the frozen lexicon, environments and temporary files are not included.
# 
# ### References
# 
# - Hutto, C. J. and Gilbert, E. (2014). VADER: A parsimonious rule-based model for sentiment analysis of social media text. *Proceedings of the International AAAI Conference on Web and Social Media*, 8(1), 216-225. (Sentiment rule, Sections 1.0.6, 1.1, 1.2; applied through NLTK 3.9.2 with the supplied frozen lexicon.)
# - Iglewicz, B. and Hoaglin, D. C. (1993). *How to Detect and Handle Outliers*. Milwaukee: ASQC Quality Press. (Modified z-score cut-off of 3.5, Section 1.3.2.)
# - Sinnott, R. W. (1984). Virtues of the haversine. *Sky and Telescope*, 68(2), 159. (Great-circle distance, Sections 1.0.8, 1.1 and 1.2, with the spec's Earth radius of 6,371 km.)
# - Pedregosa, F. et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825-2830. (Linear regression, train/test split, scalers and pairwise distances.)
# - Bird, S., Klein, E. and Loper, E. (2009). *Natural Language Processing with Python*. Sebastopol, CA: O'Reilly. (NLTK.)
# - Monash University (2026). *FIT5196 Data Wrangling, Assessment 2 specification*, Semester 2, 2026. (Published business and calculation rules, Section 3 of the specification.)
# 
# Generative AI use is described in `Group018_AI_declaration.pdf` and `AI_records/Group018_AI_index.pdf`.


