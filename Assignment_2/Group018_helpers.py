"""
Group018_helpers.py - shared functions for FIT5196 A2 (Group018).

Every section of Group018_solution.ipynb imports from this one module so the
dirty, missing and outlier workflows apply identical rules. Functions follow
the published A2 rules (spec Section 3):

* shopping carts are parsed with ``json`` (never ``eval``);
* order_price = sum(round(qty * unit_price, 2)), rounded to 2 dp;
* order_total = round(order_price * (1 - coupon/100) + delivery, 2);
* slash dates are day-first unless they start with a 4-digit year;
* Australian seasons by calendar month;
* haversine distance with R = 6371 km, nearest = smallest distance, 4 dp;
* VADER from the frozen package-local lexicon, happy if compound >= 0.05,
  and the sentinel ``No review submitted`` is happy;
* one linear delivery model per season on distance, expedited and happy.

The module holds no global data state. Notebook-level objects (the warehouse
table, VADER analyser, prices and seasonal models) are passed in explicitly.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from math import atan2, cos, radians, sin, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

OUTPUT_COLUMNS = [
    "order_id", "customer_id", "date", "nearest_warehouse", "shopping_cart",
    "order_price", "delivery_charges", "customer_lat", "customer_long",
    "coupon_discount", "order_total", "season", "is_expedited_delivery",
    "distance_to_nearest_warehouse", "latest_customer_review",
    "is_happy_customer",
]

SEASONS = ["Summer", "Autumn", "Winter", "Spring"]
SEASON_BY_MONTH = {
    12: "Summer", 1: "Summer", 2: "Summer",
    3: "Autumn", 4: "Autumn", 5: "Autumn",
    6: "Winter", 7: "Winter", 8: "Winter",
    9: "Spring", 10: "Spring", 11: "Spring",
}

NO_REVIEW_SENTINEL = "No review submitted"
EARTH_RADIUS_KM = 6371.0
MODEL_PREDICTORS = [
    "distance_to_nearest_warehouse", "is_expedited_delivery",
    "is_happy_customer",
]

# Plausible Melbourne bounding box used only as a diagnostic (spec 3.3 asks
# us to inspect whether coordinates are consistent with Melbourne).
MELBOURNE_LAT_RANGE = (-38.6, -37.4)
MELBOURNE_LONG_RANGE = (144.4, 145.6)

AUDIT_COLUMNS = [
    "source_file", "record_key", "field_name", "issue_type",
    "original_value", "corrected_value", "method", "evidence", "confidence",
]
ISSUE_TYPES = ("dirty", "missing", "outlier_row")
MISSING_TOKEN = "<MISSING>"
ROW_REMOVED_TOKEN = "ROW_REMOVED"

CONFIDENCE_LEVELS = {
    "high": ("Value is determined by a published deterministic rule "
             "(cart x inferred prices, order-total formula, calendar season, "
             "haversine nearest warehouse/distance, VADER rule) or by an "
             "unambiguous representation fix, and the repaired row then "
             "passes every independent check."),
    "medium": ("Value or decision relies on a fitted seasonal delivery model "
               "(estimated charge, expedited flag chosen by smaller residual, "
               "residual-based outlier removal) with strong held-out evidence."),
    "low": ("Ambiguous case where more than one repair is plausible; the "
            "chosen option and its alternative are explained in the notebook."),
}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def read_raw_csv(path) -> pd.DataFrame:
    """Read a CSV keeping every value as the original string; blanks stay ''."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def load_batches(paths: dict) -> dict:
    """Load each batch as strings, checking the 16-column schema.

    ``paths`` maps a batch name ('dirty', 'missing', 'outlier') to its CSV.
    Returns {name: DataFrame}. Source identity is kept by the dictionary key
    and by ``Path(path).name`` for the audit log; no column is added so the
    frames keep the exact output schema.
    """
    frames = {}
    for name, path in paths.items():
        df = read_raw_csv(path)
        if list(df.columns) != OUTPUT_COLUMNS:
            raise ValueError(f"{Path(path).name}: unexpected columns {list(df.columns)}")
        frames[name] = df
    return frames


# ---------------------------------------------------------------------------
# Frozen VADER resource
# ---------------------------------------------------------------------------

def sha256_file(path) -> str:
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def load_vader(data_dir, contract_path):
    """Verify the frozen lexicon and return (analyser, info dict).

    Stops with an error if the NLTK version or lexicon checksum differs from
    resource_contract.json, or if NLTK would load a lexicon from anywhere
    other than the supplied package. Nothing is downloaded.
    """
    import nltk

    data_dir = Path(data_dir)
    with open(contract_path, encoding="utf-8") as fh:
        contract = json.load(fh)

    lexicon_path = data_dir / contract["vader_lexicon_relative_path"]
    actual_sha = sha256_file(lexicon_path)
    if nltk.__version__ != contract["nltk_version"]:
        raise RuntimeError(f"NLTK {contract['nltk_version']} required, found {nltk.__version__}")
    if actual_sha != contract["vader_lexicon_sha256"]:
        raise RuntimeError("VADER lexicon checksum does not match resource_contract.json")

    nltk_root = (data_dir / "resources" / "nltk_data").resolve()
    nltk.data.path[:] = [str(nltk_root)]          # local resource only
    found = Path(str(nltk.data.find("sentiment/vader_lexicon.zip"))).resolve()
    if nltk_root not in found.parents:
        raise RuntimeError(f"NLTK resolved the lexicon outside the package: {found}")

    from nltk.sentiment.vader import SentimentIntensityAnalyzer
    analyser = SentimentIntensityAnalyzer()
    info = {
        "nltk_version": nltk.__version__,
        "expected_sha256": contract["vader_lexicon_sha256"],
        "actual_sha256": actual_sha,
        "checksum_ok": True,
        "threshold": float(contract["compound_threshold"]),
        "lexicon_loaded_from": str(Path(lexicon_path).as_posix()),
    }
    return analyser, info


def vader_compound(review_text, analyser):
    """Compound score of the review exactly as supplied (None for sentinel)."""
    if review_text == NO_REVIEW_SENTINEL:
        return None
    return analyser.polarity_scores(review_text)["compound"]


def vader_happy(review_text, analyser, threshold: float = 0.05) -> bool:
    """Published rule: sentinel -> True, else compound >= threshold."""
    if review_text == NO_REVIEW_SENTINEL:
        return True
    return analyser.polarity_scores(review_text)["compound"] >= threshold


# ---------------------------------------------------------------------------
# Booleans and number formatting
# ---------------------------------------------------------------------------

def boolean_to_int(value) -> int:
    """'True'/'1' -> 1, 'False'/'0' -> 0 (case-insensitive); else ValueError."""
    text = str(value).strip().lower()
    if text in ("true", "1"):
        return 1
    if text in ("false", "0"):
        return 0
    raise ValueError(f"Unexpected boolean value: {value!r}")


def bool_to_text(value) -> str:
    """Output representation used in the source files: 'True' / 'False'."""
    return "True" if bool(value) else "False"


def is_valid_boolean_text(value) -> bool:
    return str(value).strip().lower() in ("true", "false", "1", "0")


def fmt_num(value, dp: int) -> str:
    """Round to ``dp`` and write like the source files (no trailing zeros):
    5291.50 -> '5291.5', 4313.00 -> '4313'. Equivalent in meaning per spec 5."""
    text = f"{round(float(value), dp):.{dp}f}".rstrip("0").rstrip(".")
    return text if text not in ("", "-0") else "0"


def money(value) -> float:
    return round(float(value), 2)


def km(value) -> float:
    return round(float(value), 4)


# ---------------------------------------------------------------------------
# Shopping cart and prices
# ---------------------------------------------------------------------------

def parse_cart(cart_text):
    """Parse shopping_cart JSON and validate its structure."""
    cart = json.loads(cart_text)
    if not isinstance(cart, list):
        raise ValueError("shopping_cart must be a JSON list")
    for item in cart:
        if not isinstance(item, dict):
            raise ValueError("Each cart item must be a JSON object")
        if "product" not in item or "quantity" not in item:
            raise ValueError("Each cart item must contain product and quantity")
        if not isinstance(item["product"], str):
            raise ValueError("Product name must be a string")
        qty = item["quantity"]
        if not isinstance(qty, int) or isinstance(qty, bool) or qty <= 0:
            raise ValueError("Quantity must be a positive integer")
    return cart


def cart_products(frames) -> list:
    """Sorted list of every product appearing in the given frames' carts."""
    return sorted({item["product"]
                   for df in frames for cart in df["shopping_cart"]
                   for item in parse_cart(cart)})


def quantity_matrix(df: pd.DataFrame, products: list) -> np.ndarray:
    """Rows = orders, columns = products, values = summed cart quantities."""
    index = {p: j for j, p in enumerate(products)}
    X = np.zeros((len(df), len(products)))
    for i, cart in enumerate(df["shopping_cart"]):
        for item in parse_cart(cart):
            X[i, index[item["product"]]] += item["quantity"]
    return X


def infer_prices(train_df: pd.DataFrame, products: list):
    """Least-squares current unit prices from cart/order_price equations.

    Returns (prices dict rounded to cents, diagnostics dict).
    ``train_df`` must hold only rows whose order_price is reliable.
    """
    X = quantity_matrix(train_df, products)
    y = train_df["order_price"].astype(float).to_numpy()
    rank = int(np.linalg.matrix_rank(X))
    if rank < len(products):
        raise ValueError(f"Quantity matrix rank {rank} < {len(products)} products")
    raw, *_ = np.linalg.lstsq(X, y, rcond=None)
    prices = {p: money(v) for p, v in zip(products, raw)}
    diagnostics = {
        "equations": len(y),
        "unknowns": len(products),
        "rank": rank,
        "max_distance_from_whole_cents": float(np.max(np.abs(raw - np.round(raw, 2)))),
        "raw_prices": dict(zip(products, raw)),
    }
    return prices, diagnostics


def calculate_order_price(cart_text, unit_prices: dict) -> float:
    """Spec 3.2 step 1: round each item amount, then round the sum."""
    total = 0.0
    for item in parse_cart(cart_text):
        if item["product"] not in unit_prices:
            raise KeyError(f"No inferred price for {item['product']}")
        total += round(item["quantity"] * float(unit_prices[item["product"]]), 2)
    return round(total, 2)


def calculate_order_total(order_price, coupon_discount, delivery_charges) -> float:
    """Spec 3.2: discount applies to item price only; round once at the end."""
    return round(float(order_price) * (1 - float(coupon_discount) / 100)
                 + float(delivery_charges), 2)


def delivery_from_total(order_total, order_price, coupon_discount) -> float:
    """Rearranged order-total formula: delivery = total - discounted price."""
    return round(float(order_total)
                 - float(order_price) * (1 - float(coupon_discount) / 100), 2)


def price_from_total(order_total, delivery_charges, coupon_discount) -> float:
    """Rearranged order-total formula (undefined when coupon is 100%)."""
    factor = 1 - float(coupon_discount) / 100
    if factor == 0:
        raise ZeroDivisionError("coupon_discount of 100 makes order_price unrecoverable")
    return round((float(order_total) - float(delivery_charges)) / factor, 2)


# ---------------------------------------------------------------------------
# Dates and seasons
# ---------------------------------------------------------------------------

def parse_order_date(value) -> str:
    """Return YYYY-MM-DD. Slash dates are day-first unless year-first."""
    text = str(value).strip()
    if text == "":
        raise ValueError("Date is blank")
    if "/" in text:
        parts = text.split("/")
        if len(parts) != 3:
            raise ValueError(f"Unrecognised date: {value!r}")
        fmt = "%Y/%m/%d" if len(parts[0]) == 4 else "%d/%m/%Y"
        return datetime.strptime(text, fmt).strftime("%Y-%m-%d")
    for fmt in ("%Y-%m-%d", "%b %d, %Y", "%B %d, %Y", "%d %b %Y", "%d %B %Y"):
        try:
            return datetime.strptime(text, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    raise ValueError(f"Unrecognised date format: {value!r}")


def date_format_label(value) -> str:
    """Diagnostic label for how a raw date is written."""
    text = str(value).strip()
    if text == "":
        return "blank"
    if len(text) == 10 and text[4] == "-" and text[7] == "-":
        return "YYYY-MM-DD"
    if "/" in text:
        return "YYYY/MM/DD" if len(text.split("/")[0]) == 4 else "DD/MM/YYYY"
    if "," in text:
        return "Mon DD, YYYY"
    return "other"


def month_to_season(value) -> str:
    """Australian season from a month number or any supported date string."""
    if isinstance(value, (int, np.integer)):
        month = int(value)
    else:
        month = int(parse_order_date(value)[5:7])
    if month not in SEASON_BY_MONTH:
        raise ValueError("Month must be between 1 and 12")
    return SEASON_BY_MONTH[month]


# ---------------------------------------------------------------------------
# Location
# ---------------------------------------------------------------------------

def haversine_km(lat1, lon1, lat2, lon2) -> float:
    """Great-circle distance in km with R = 6371 (unrounded)."""
    lat1, lon1, lat2, lon2 = map(radians, map(float, (lat1, lon1, lat2, lon2)))
    a = (sin((lat2 - lat1) / 2) ** 2
         + cos(lat1) * cos(lat2) * sin((lon2 - lon1) / 2) ** 2)
    return EARTH_RADIUS_KM * 2 * atan2(sqrt(a), sqrt(1 - a))


def nearest_warehouse(customer_lat, customer_long, warehouses_df):
    """(warehouse name, distance rounded to 4 dp) of the closest warehouse."""
    best_name, best_dist = None, float("inf")
    for name, lat, lon in warehouses_df[["warehouse", "latitude", "longitude"]].itertuples(index=False):
        dist = haversine_km(customer_lat, customer_long, lat, lon)
        if dist < best_dist:
            best_name, best_dist = name, dist
    return best_name, km(best_dist)


def in_melbourne(lat, lon) -> bool:
    lat, lon = float(lat), float(lon)
    return (MELBOURNE_LAT_RANGE[0] <= lat <= MELBOURNE_LAT_RANGE[1]
            and MELBOURNE_LONG_RANGE[0] <= lon <= MELBOURNE_LONG_RANGE[1])


# ---------------------------------------------------------------------------
# Seasonal delivery models
# ---------------------------------------------------------------------------

def model_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Numeric model matrix (season, 3 predictors, delivery_charges)."""
    out = pd.DataFrame({
        "order_id": df["order_id"].to_numpy(),
        "season": df["season"].to_numpy(),
        "distance_to_nearest_warehouse": df["distance_to_nearest_warehouse"].astype(float).to_numpy(),
        "is_expedited_delivery": df["is_expedited_delivery"].map(boolean_to_int).to_numpy(),
        "is_happy_customer": df["is_happy_customer"].map(boolean_to_int).to_numpy(),
        "delivery_charges": df["delivery_charges"].astype(float).to_numpy(),
    })
    return out


def fit_seasonal_models(train_df: pd.DataFrame, test_size: float = 0.2,
                        random_state: int = 42):
    """Fit one LinearRegression per season with a reproducible held-out split.

    Held-out metrics come from a model fitted on the training split only.
    The returned final models are then refitted on all supplied clean rows of
    that season (the evaluation already established the relationship).

    Returns (final_models dict, results DataFrame, held-out residual DataFrame).
    """
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import mean_absolute_error, r2_score
    from sklearn.model_selection import train_test_split

    data = model_frame(train_df)
    models, rows, resid_rows = {}, [], []
    for season in SEASONS:
        part = data[data["season"] == season]
        X, y = part[MODEL_PREDICTORS], part["delivery_charges"]
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=test_size, random_state=random_state)
        eval_model = LinearRegression().fit(X_tr, y_tr)
        pred = eval_model.predict(X_te)
        resid = y_te.to_numpy() - pred

        final = LinearRegression().fit(X, y)
        models[season] = final
        full_resid = y.to_numpy() - final.predict(X)

        rows.append({
            "season": season,
            "n_clean": len(part), "n_train": len(X_tr), "n_test": len(X_te),
            "heldout_R2": r2_score(y_te, pred),
            "heldout_MAE": mean_absolute_error(y_te, pred),
            "heldout_max_abs_resid": float(np.max(np.abs(resid))),
            "intercept": final.intercept_,
            "coef_distance": final.coef_[0],
            "coef_expedited": final.coef_[1],
            "coef_happy": final.coef_[2],
            "full_max_abs_resid": float(np.max(np.abs(full_resid))),
        })
        resid_rows.append(pd.DataFrame({
            "season": season, "observed": y_te.to_numpy(),
            "predicted": pred, "residual": resid}))
    return models, pd.DataFrame(rows), pd.concat(resid_rows, ignore_index=True)


def predict_delivery(models: dict, season, distance, expedited, happy) -> float:
    """Expected delivery charge (unrounded) from the season's model.

    ``expedited`` / ``happy`` may be bools, 0/1 or 'True'/'False' text.
    """
    to01 = lambda v: v if isinstance(v, (int, np.integer)) and not isinstance(v, bool) else boolean_to_int(v)
    X = pd.DataFrame([[float(distance), to01(expedited), to01(happy)]],
                     columns=MODEL_PREDICTORS)
    return float(models[season].predict(X)[0])


def delivery_residuals(df: pd.DataFrame, models: dict) -> pd.Series:
    """Observed minus expected delivery charge for every row of ``df``."""
    data = model_frame(df)
    out = pd.Series(np.nan, index=df.index, dtype=float)
    for season, part in data.groupby("season"):
        pred = models[season].predict(part[MODEL_PREDICTORS])
        out.iloc[part.index] = part["delivery_charges"].to_numpy() - pred
    return out


# ---------------------------------------------------------------------------
# Rule checks (used for EDA, dirty diagnosis and final validation)
# ---------------------------------------------------------------------------

RULE_DESCRIPTIONS = {
    "date_parseable": "date parses under the published date rule",
    "date_iso_format": "date already written as YYYY-MM-DD",
    "season_matches_date": "season equals the calendar season of date",
    "warehouse_valid_name": "nearest_warehouse is a name in warehouses.csv",
    "coords_in_melbourne": "customer_lat/long fall in the Melbourne area",
    "warehouse_is_nearest": "nearest_warehouse equals haversine nearest",
    "distance_matches": "distance equals haversine distance (<= 0.0001 km)",
    "booleans_valid": "both boolean fields use True/False/1/0",
    "price_matches_cart": "order_price equals cart x inferred prices (<= 0.01)",
    "total_matches_formula": "order_total equals the published formula (<= 0.01)",
    "happy_matches_vader": "is_happy_customer equals the VADER rule",
    "delivery_matches_model": "|delivery - seasonal model| <= tolerance",
}


def rule_checks(df, warehouses_df, unit_prices, analyser, models,
                threshold=0.05, delivery_tol=0.05) -> pd.DataFrame:
    """Evaluate every published rule on every row.

    Returns a DataFrame indexed like ``df`` with one column per rule:
    True = passes, False = fails, pd.NA = cannot be evaluated because a
    needed input is blank or itself unparseable. Checks use the row's own
    values so a single corrupted field can make several dependent checks
    fail; the caller decides which field is responsible.
    """
    valid_names = set(warehouses_df["warehouse"])
    out = []
    for _, r in df.iterrows():
        res = dict.fromkeys(RULE_DESCRIPTIONS, pd.NA)
        blank = lambda c: r[c] == ""

        iso = None
        if not blank("date"):
            try:
                iso = parse_order_date(r["date"])
                res["date_parseable"] = True
                res["date_iso_format"] = (r["date"] == iso)
            except ValueError:
                res["date_parseable"] = False
                res["date_iso_format"] = False
        if iso is not None and not blank("season"):
            res["season_matches_date"] = (r["season"] == month_to_season(iso))

        if not blank("nearest_warehouse"):
            res["warehouse_valid_name"] = r["nearest_warehouse"] in valid_names
        res["coords_in_melbourne"] = in_melbourne(r["customer_lat"], r["customer_long"])
        near, dist = nearest_warehouse(r["customer_lat"], r["customer_long"], warehouses_df)
        if not blank("nearest_warehouse"):
            res["warehouse_is_nearest"] = (r["nearest_warehouse"] == near)
        if not blank("distance_to_nearest_warehouse"):
            res["distance_matches"] = abs(float(r["distance_to_nearest_warehouse"]) - dist) <= 1e-4 + 1e-9

        flags = [r["is_expedited_delivery"], r["is_happy_customer"]]
        if all(f != "" for f in flags):
            res["booleans_valid"] = all(is_valid_boolean_text(f) for f in flags)

        if not blank("order_price"):
            res["price_matches_cart"] = abs(float(r["order_price"])
                                            - calculate_order_price(r["shopping_cart"], unit_prices)) <= 0.01 + 1e-9
        if not (blank("order_price") or blank("delivery_charges") or blank("order_total")):
            res["total_matches_formula"] = abs(float(r["order_total"]) - calculate_order_total(
                r["order_price"], r["coupon_discount"], r["delivery_charges"])) <= 0.01 + 1e-9

        if not blank("is_happy_customer") and is_valid_boolean_text(r["is_happy_customer"]):
            res["happy_matches_vader"] = (boolean_to_int(r["is_happy_customer"])
                                          == int(vader_happy(r["latest_customer_review"], analyser, threshold)))

        needed = ["season", "distance_to_nearest_warehouse", "is_expedited_delivery",
                  "is_happy_customer", "delivery_charges"]
        if (models is not None and all(r[c] != "" for c in needed)
                and r["season"] in models
                and is_valid_boolean_text(r["is_expedited_delivery"])
                and is_valid_boolean_text(r["is_happy_customer"])):
            expected = predict_delivery(models, r["season"], r["distance_to_nearest_warehouse"],
                                        r["is_expedited_delivery"], r["is_happy_customer"])
            res["delivery_matches_model"] = abs(float(r["delivery_charges"]) - expected) <= delivery_tol
        out.append(res)
    return pd.DataFrame(out, index=df.index).astype("boolean")


def rule_summary(checks_by_batch: dict) -> pd.DataFrame:
    """Pass / fail / not-evaluable counts per rule and batch."""
    rows = []
    for batch, checks in checks_by_batch.items():
        for rule in checks.columns:
            col = checks[rule]
            rows.append({"batch": batch, "rule": rule,
                         "passed": int((col == True).sum()),
                         "failed": int((col == False).sum()),
                         "not_evaluable": int(col.isna().sum())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Audit trail
# ---------------------------------------------------------------------------

class ChangeRecorder:
    """Collects one record per changed field / removed outlier as code runs.

    Sections 1.1-1.3 call ``log`` or ``log_removal`` at the moment a value is changed,
    and Task 2 exports ``to_frame()`` directly as audit_log.csv.
    """

    def __init__(self):
        self.records = []

    def log(self, source_file, record_key, field_name, issue_type,
            original_value, corrected_value, method, evidence, confidence):
        if issue_type not in ISSUE_TYPES:
            raise ValueError(f"issue_type must be one of {ISSUE_TYPES}")
        if confidence not in CONFIDENCE_LEVELS:
            raise ValueError(f"confidence must be one of {tuple(CONFIDENCE_LEVELS)}")
        original = MISSING_TOKEN if str(original_value) == "" else str(original_value)
        self.records.append(dict(zip(AUDIT_COLUMNS, [
            str(source_file), str(record_key), field_name, issue_type,
            original, str(corrected_value), method, evidence, confidence])))

    def log_removal(self, source_file, record_key, original_charge, method,
                    evidence, confidence="medium"):
        self.log(source_file, record_key, "delivery_charges", "outlier_row",
                 original_charge, ROW_REMOVED_TOKEN, method, evidence, confidence)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.records, columns=AUDIT_COLUMNS)

    def __len__(self):
        return len(self.records)


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def write_clean_csv(df: pd.DataFrame, path) -> None:
    """Write the exact 16-column schema, no index, UTF-8, IDs as strings."""
    missing = [c for c in OUTPUT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing output columns: {missing}")
    if df["order_id"].duplicated().any():
        raise ValueError("Duplicate order IDs in output")
    df[OUTPUT_COLUMNS].to_csv(path, index=False, encoding="utf-8")
