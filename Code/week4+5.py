"""IDX Exchange | Weeks 4–5 cleaning and quality audit.
Run from the project root: python3 "Code/week4+5.py"
Source: Week 3 mortgage-enriched CSVs. Output: data/processed/week4/.

"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "processed" / "week3"
OUTPUT = ROOT / "data" / "processed" / "week4"
OUTPUT.mkdir(parents=True, exist_ok=True)

DATE_COLUMNS = ["CloseDate", "PurchaseContractDate", "ListingContractDate", "ContractStatusChangeDate"]
NUMERIC_COLUMNS = ["ClosePrice", "ListPrice", "OriginalListPrice", "LivingArea", "LotSizeAcres", "YearBuilt", "DaysOnMarket", "BedroomsTotal", "BathroomsTotalInteger", "Latitude", "Longitude", "rate_30yr_fixed"]
NUMERIC_FLAGS = ["invalid_close_price_flag", "invalid_living_area_flag", "negative_dom_flag", "negative_bedrooms_flag", "negative_bathrooms_flag"]
DATE_FLAGS = ["listing_after_close_flag", "purchase_after_close_flag", "negative_timeline_flag"]
GEO_FLAGS = ["missing_coordinates_flag", "zero_coordinates_flag", "positive_longitude_flag", "outside_california_bounds_flag", "out_of_state_flag", "implausible_coordinates_flag", "invalid_geographic_flag"]
# Optional: discuss these columns with the team before changing this setting.
DROP_HIGH_MISSING_COLUMNS = False
HIGH_MISSING_THRESHOLD = 90


def flag_summary(df, columns):
    return pd.DataFrame({"flag": columns, "record_count": [int(df[c].sum()) for c in columns],
                         "percent": [round(float(df[c].mean()) * 100, 2) for c in columns]})


def flag_data(df):
    for col in DATE_COLUMNS:
        if col in df:
            df[col] = pd.to_datetime(df[col], format="mixed", errors="coerce")
    for col in NUMERIC_COLUMNS:
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    def numeric_invalid(col, op):
        if col not in df:
            return pd.Series(False, index=df.index)
        return df[col].notna() & op(df[col])

    df["invalid_close_price_flag"] = numeric_invalid("ClosePrice", lambda s: s <= 0)
    df["invalid_living_area_flag"] = numeric_invalid("LivingArea", lambda s: s <= 0)
    df["negative_dom_flag"] = numeric_invalid("DaysOnMarket", lambda s: s < 0)
    df["negative_bedrooms_flag"] = numeric_invalid("BedroomsTotal", lambda s: s < 0)
    df["negative_bathrooms_flag"] = numeric_invalid("BathroomsTotalInteger", lambda s: s < 0)
    df["invalid_numeric_flag"] = df[NUMERIC_FLAGS].any(axis=1)

    df["listing_after_close_flag"] = df["ListingContractDate"] > df["CloseDate"]
    df["purchase_after_close_flag"] = df["PurchaseContractDate"] > df["CloseDate"]
    df["negative_timeline_flag"] = ((df["ListingContractDate"] > df["PurchaseContractDate"]) |
                                     df["listing_after_close_flag"] | df["purchase_after_close_flag"])

    lat, lon = df["Latitude"], df["Longitude"]
    df["missing_coordinates_flag"] = lat.isna() | lon.isna()
    df["zero_coordinates_flag"] = lat.eq(0) | lon.eq(0)
    df["positive_longitude_flag"] = lon.gt(0)
    # Approximate bounding rectangle, not the actual CA border polygon.
    df["outside_california_bounds_flag"] = (lat.notna() & lon.notna() &
        (~lat.between(32, 42.1) | ~lon.between(-124.5, -114)))
    state = df["StateOrProvince"].astype("string").str.strip().str.upper() if "StateOrProvince" in df else pd.Series(pd.NA, index=df.index, dtype="string")
    df["out_of_state_flag"] = (state.notna() & ~state.isin(["CA", "CALIFORNIA"])).fillna(False).astype(bool)
    df["implausible_coordinates_flag"] = lat.abs().gt(90) | lon.abs().gt(180)
    df["invalid_geographic_flag"] = df[[c for c in GEO_FLAGS if c != "invalid_geographic_flag"]].any(axis=1)
    return df


def duplicate_review(df):
    rows = []
    for duplicate in [c for c in df.columns if c.endswith(".1")]:
        base = duplicate[:-2]
        if base not in df:
            rows.append({"base_column": base, "duplicate_column": duplicate,
                         "matching_count": 0, "conflicting_count": 0,
                         "duplicate_only_count": 0, "base_only_count": 0,
                         "both_missing_count": 0, "exact_duplicate": False,
                         "decision": "review: base column not found"})
            continue
        a, b = df[base], df[duplicate]
        both = a.notna() & b.notna()
        match = both & a.eq(b).fillna(False)
        conflict = both & ~a.eq(b).fillna(False)
        duplicate_only = a.isna() & b.notna()
        base_only = a.notna() & b.isna()
        exact = bool(a.equals(b))
        rows.append({"base_column": base, "duplicate_column": duplicate,
                     "matching_count": int(match.sum()), "conflicting_count": int(conflict.sum()),
                     "duplicate_only_count": int(duplicate_only.sum()),
                     "base_only_count": int(base_only.sum()),
                     "both_missing_count": int((a.isna() & b.isna()).sum()),
                     "exact_duplicate": exact,
                     "decision": "remove" if exact else "retain for review"})
    return pd.DataFrame(rows, columns=["base_column", "duplicate_column", "matching_count",
        "conflicting_count", "duplicate_only_count", "base_only_count",
        "both_missing_count", "exact_duplicate", "decision"])


def sample(df, mask, fields, limit=10):
    available = [c for c in fields if c in df]
    return df.loc[mask, available].head(limit)


def clean(df, name):
    print(f"\n{name.upper()} — original rows: {len(df):,}")
    df = flag_data(df.copy())
    before = len(df)
    flags = NUMERIC_FLAGS + ["invalid_numeric_flag"] + DATE_FLAGS + GEO_FLAGS
    flag_summary(df, flags).to_csv(OUTPUT / f"{name}_quality_summary.csv", index=False)

    sample(df, df["invalid_numeric_flag"], ["ListingId", "ClosePrice", "LivingArea", "DaysOnMarket", "BedroomsTotal", "BathroomsTotalInteger"] + NUMERIC_FLAGS).to_csv(OUTPUT / f"{name}_numeric_examples.csv", index=False)
    sample(df, df["negative_timeline_flag"], ["ListingId"] + DATE_COLUMNS + DATE_FLAGS).to_csv(OUTPUT / f"{name}_date_examples.csv", index=False)
    geo_fields = ["ListingId", "City", "CountyOrParish", "StateOrProvince", "Latitude", "Longitude"] + GEO_FLAGS
    sample(df, df["invalid_geographic_flag"], geo_fields).to_csv(OUTPUT / f"{name}_geographic_examples.csv", index=False)
    nonmissing_geo_issue = df["invalid_geographic_flag"] & ~df["missing_coordinates_flag"]
    sample(df, nonmissing_geo_issue, geo_fields).to_csv(OUTPUT / f"{name}_suspicious_geo_examples.csv", index=False)

    numeric_removed = int(df["invalid_numeric_flag"].sum())
    df = df.loc[~df["invalid_numeric_flag"]].copy()
    if name == "sold":
        core_missing = df["ClosePrice"].isna() | df["CloseDate"].isna()
    else:
        core_missing = df["ListPrice"].isna() | df["ListPrice"].le(0) | df["ListingContractDate"].isna()
    core_removed = int(core_missing.sum())
    df = df.loc[~core_missing].copy()

    # The full duplicate review is performed on rows remaining after numeric/core filtering.
    review = duplicate_review(df)
    review.to_csv(OUTPUT / f"{name}_duplicate_review.csv", index=False)
    duplicates_to_drop = review.loc[review["exact_duplicate"], "duplicate_column"].tolist()
    df = df.drop(columns=duplicates_to_drop + ["BusinessType"], errors="ignore")

    high_missing = (df.isna().mean().mul(100).loc[lambda s: s > HIGH_MISSING_THRESHOLD]
                    .sort_values(ascending=False).rename("missing_percent"))
    high_missing.rename_axis("column").reset_index().to_csv(OUTPUT / f"{name}_high_missing_columns.csv", index=False)
    if DROP_HIGH_MISSING_COLUMNS:
        protected = set(DATE_COLUMNS + NUMERIC_COLUMNS + flags + ["ListingId", "ListingKey"])
        df = df.drop(columns=[c for c in high_missing.index if c not in protected])

    flag_summary(df, DATE_FLAGS + GEO_FLAGS).to_csv(OUTPUT / f"{name}_remaining_flags.csv", index=False)
    pd.DataFrame({"Column": df.columns, "Data Type": df.dtypes.astype(str).values}).to_csv(OUTPUT / f"{name}_data_types.csv", index=False)
    row_summary = pd.DataFrame({"Stage": ["Before cleaning", "Invalid numeric values removed", "Missing core fields removed", "After cleaning"],
                                "Rows": [before, numeric_removed, core_removed, len(df)]})
    row_summary.to_csv(OUTPUT / f"{name}_row_summary.csv", index=False)
    df.to_csv(OUTPUT / f"{name}_cleaned.csv", index=False)
    print(row_summary.to_string(index=False))
    print(f"Date flags retained: {int(df['negative_timeline_flag'].sum()):,}; geographic flags retained: {int(df['invalid_geographic_flag'].sum()):,}")
    print(f"Confirmed duplicate columns removed: {duplicates_to_drop}")
    print(f"Columns >{HIGH_MISSING_THRESHOLD}% missing: {len(high_missing)} (auto-drop={DROP_HIGH_MISSING_COLUMNS})")
    print(f"Saved {name}_cleaned.csv ({len(df):,} rows × {len(df.columns)} columns)")
    return df


def main():
    for name, filename in [("sold", "sold_with_mortgage_rates.csv"),
                           ("listings", "listings_with_mortgage_rates.csv")]:
        source_file = SOURCE / filename
        if not source_file.exists():
            raise FileNotFoundError(f"Missing Week 3 input: {source_file}")
        clean(pd.read_csv(source_file, low_memory=False), name)
    print("\nWeeks 4–5 complete. Open Code/week4+5_review.ipynb to present results.")

if __name__ == "__main__":
    main()
