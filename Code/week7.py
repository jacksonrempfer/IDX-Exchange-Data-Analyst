"""IDX Exchange — Week 7: Outlier Detection and Data Quality.

Place in: IDX Exchange/Code/week7.py
Inputs:   data/processed/week6/sold_week6.csv
          data/processed/week6/listings_week6.csv
Outputs:  data/processed/week7/ (separate flagged and filtered datasets,
          IQR thresholds, flag counts, and a written before/after summary)

Run from the project's root directory:
    python3 Code/week7.py

Methodology:
- Independently calculate Tukey's 1.5*IQR fences for each dataset and metric.
- Required/core metrics: ClosePrice, LivingArea, DaysOnMarket.
- Additional diagnostic-only metrics: PriceRatio, PricePerSqFt.
- Add flags to *all* source records; never alter the Week 6 CSVs.
- Filtered dataset removes core IQR flags and clearly invalid core numeric
  entries. Missing ClosePrice on listing records is expected and retained.
- Ratio, price/sqft, percentile-tail, and future-date flags are for review only;
  they do not automatically remove records.
- Global price fences can exclude genuine luxury housing, so retain the flagged
  dataset and review geography/property-type effects before dashboard use.
"""

from pathlib import Path
import gc
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "processed" / "week6"
OUTPUT = ROOT / "data" / "processed" / "week7"
OUTPUT.mkdir(parents=True, exist_ok=True)

FILES = {"sold": "sold_week6.csv", "listings": "listings_week6.csv"}
CORE_METRICS = ["ClosePrice", "LivingArea", "DaysOnMarket"]
DIAGNOSTIC_METRICS = ["PriceRatio", "PricePerSqFt"]
ALL_METRICS = CORE_METRICS + DIAGNOSTIC_METRICS
IQR_MULTIPLIER = 1.5
# The existing MLS inputs cover January 2024 through April 2026.
# Flag (but do not delete) closing dates beyond this coverage period.
LAST_DATA_MONTH = "2026-04-30"


def iqr_flags(series, multiplier=IQR_MULTIPLIER):
    """Return boolean IQR/tail flags and a reproducible threshold summary.

    NA and nonfinite observations are excluded when calculating thresholds.
    Missing values are NOT automatically considered outliers.
    """
    s = pd.to_numeric(series, errors="coerce").astype("float64")
    finite = s.notna() & np.isfinite(s)
    observed = s[finite]
    if observed.empty:
        details = {k: np.nan for k in (
            "Q1", "Q3", "IQR", "LowerFence", "UpperFence", "P01", "P99"
        )}
        details["ValidObservations"] = 0
        return pd.Series(False, index=s.index), pd.Series(False, index=s.index), details

    q1, q3 = observed.quantile([0.25, 0.75])
    spread = q3 - q1
    lower, upper = q1 - multiplier * spread, q3 + multiplier * spread
    p01, p99 = observed.quantile([0.01, 0.99])
    outlier = (finite & ((s < lower) | (s > upper))).fillna(False)
    tail = (finite & ((s < p01) | (s > p99))).fillna(False)
    details = {
        "ValidObservations": int(len(observed)),
        "Q1": float(q1), "Q3": float(q3), "IQR": float(spread),
        "LowerFence": float(lower), "UpperFence": float(upper),
        "P01": float(p01), "P99": float(p99),
    }
    return outlier, tail, details


def numeric_summary(df):
    """Compute meaningful before/after medians, and ratio mean for diagnostics."""
    keys = ["ClosePrice", "LivingArea", "DaysOnMarket", "PriceRatio", "PricePerSqFt"]
    result = {}
    for col in keys:
        s = pd.to_numeric(df[col], errors="coerce")
        s = s.where(np.isfinite(s))
        result[f"Median_{col}"] = float(s.median()) if s.notna().any() else np.nan
    ratio = pd.to_numeric(df["PriceRatio"], errors="coerce")
    ratio = ratio.where(np.isfinite(ratio))
    result["Mean_PriceRatio"] = float(ratio.mean()) if ratio.notna().any() else np.nan
    return result


def build_flagged(df, name):
    """Generate transparent, non-destructive outlier and quality flags."""
    missing_columns = set(ALL_METRICS) - set(df.columns)
    if missing_columns:
        raise ValueError(f"{name}: Week 6 input missing columns: {sorted(missing_columns)}")
    # No extra copy: these MLS files can be very large on a laptop.
    flagged = df
    thresholds = []
    flag_counts = []

    for col in ALL_METRICS:
        original = pd.to_numeric(flagged[col], errors="coerce")
        # Make invalid infinite values visible; they cannot be used in IQR fences.
        invalid_infinite = original.notna() & ~np.isfinite(original)
        flagged[f"InvalidNonFinite_{col}"] = invalid_infinite.fillna(False)
        flagged[col] = original.where(~invalid_infinite, np.nan)
        is_outlier, is_tail, stats = iqr_flags(flagged[col])
        flagged[f"IQR_{col}"] = is_outlier.to_numpy(dtype=bool)
        flagged[f"PercentileTail_{col}"] = is_tail.to_numpy(dtype=bool)
        stats.update({
            "Dataset": name,
            "Metric": col,
            "IQRMultiplier": IQR_MULTIPLIER,
            "IQRFlaggedRows": int(is_outlier.sum()),
            "PercentileTailRows": int(is_tail.sum()),
            "NonFiniteRows": int(invalid_infinite.sum()),
        })
        thresholds.append(stats)
        flag_counts.append({
            "Dataset": name,
            "Flag": f"IQR_{col}",
            "FlaggedRows": int(is_outlier.sum()),
            "PercentOfAllRows": round(100 * is_outlier.mean(), 2),
        })

    # Missing ClosePrice is normal for an unsold listing, but not for sold data.
    flagged["Invalid_ClosePrice"] = (
        flagged["ClosePrice"].notna() & (flagged["ClosePrice"] <= 0)
    ) | flagged["InvalidNonFinite_ClosePrice"]
    if name == "sold":
        flagged["Invalid_ClosePrice"] |= flagged["ClosePrice"].isna()

    flagged["Invalid_LivingArea"] = (
        flagged["LivingArea"].notna() & (flagged["LivingArea"] <= 0)
    ) | flagged["InvalidNonFinite_LivingArea"]
    flagged["Invalid_DaysOnMarket"] = (
        flagged["DaysOnMarket"].notna() & (flagged["DaysOnMarket"] < 0)
    ) | flagged["InvalidNonFinite_DaysOnMarket"]

    flagged["Flag_CoreIQR"] = flagged[[f"IQR_{c}" for c in CORE_METRICS]].any(axis=1)
    flagged["Flag_BusinessRule"] = flagged[[f"Invalid_{c}" for c in CORE_METRICS]].any(axis=1)
    flagged["Flag_PriceMetricIQR"] = flagged[[f"IQR_{c}" for c in DIAGNOSTIC_METRICS]].any(axis=1)

    # Review flags, not automatic exclusion rules.
    if "CloseDate" in flagged:
        close_dates = pd.to_datetime(flagged["CloseDate"], errors="coerce")
        flagged["Review_CloseDateAfterCoverage"] = close_dates > pd.Timestamp(LAST_DATA_MONTH)
    else:
        flagged["Review_CloseDateAfterCoverage"] = False

    # Apply only handbook's three required IQR fields + definite numeric invalids.
    flagged["ExcludeFromWeek7Filtered"] = (
        flagged["Flag_CoreIQR"] | flagged["Flag_BusinessRule"]
    )
    flagged["Week7FilterReason"] = "Kept"
    both = flagged["Flag_CoreIQR"] & flagged["Flag_BusinessRule"]
    only_iqr = flagged["Flag_CoreIQR"] & ~flagged["Flag_BusinessRule"]
    only_invalid = flagged["Flag_BusinessRule"] & ~flagged["Flag_CoreIQR"]
    flagged.loc[only_iqr, "Week7FilterReason"] = "IQR"
    flagged.loc[only_invalid, "Week7FilterReason"] = "Invalid_value"
    flagged.loc[~flagged["ExcludeFromWeek7Filtered"], "Week7FilterReason"] = "Kept"

    for col in ["Flag_CoreIQR", "Flag_BusinessRule", "Flag_PriceMetricIQR",
                "Review_CloseDateAfterCoverage", "ExcludeFromWeek7Filtered"]:
        count = int(flagged[col].sum())
        flag_counts.append({
            "Dataset": name, "Flag": col,
            "FlaggedRows": count,
            "PercentOfAllRows": round(100 * count / len(flagged), 2) if len(flagged) else 0,
        })

    return flagged, pd.DataFrame(thresholds), pd.DataFrame(flag_counts)


def process_dataset(name, filename):
    path = SOURCE / filename
    if not path.is_file():
        raise FileNotFoundError(
            f"Cannot find {path}. Run your Week 6 script first, "
            "and make sure week7.py is inside the Code folder."
        )
    print(f"\nProcessing {name.upper()} from {path}...")
    df = pd.read_csv(path, low_memory=False)
    before_count = len(df)
    stats_before = numeric_summary(df)
    flagged, thresholds, counts = build_flagged(df, name)
    del df
    assert len(flagged) == before_count, "Flagging must preserve every source row"

    keep = ~flagged["ExcludeFromWeek7Filtered"]
    filtered = flagged.loc[keep].copy()
    stats_after = numeric_summary(filtered)
    removed_count = before_count - len(filtered)
    assert len(filtered) + removed_count == before_count

    flagged.to_csv(OUTPUT / f"{name}_week7_flagged.csv", index=False)
    filtered.to_csv(OUTPUT / f"{name}_week7_filtered.csv", index=False)
    thresholds.to_csv(OUTPUT / f"{name}_week7_iqr_thresholds.csv", index=False)
    counts.to_csv(OUTPUT / f"{name}_week7_flag_counts.csv", index=False)

    comparison = {
        "Dataset": name,
        "RowsBefore": before_count,
        "RowsAfter": len(filtered),
        "RowsExcluded": removed_count,
        "ExcludedPercent": round(100 * removed_count / before_count, 2) if before_count else 0,
        "CoreIQRFlagged": int(flagged["Flag_CoreIQR"].sum()),
        "InvalidNumericFlagged": int(flagged["Flag_BusinessRule"].sum()),
        "PriceMetricIQRFlagged_ReviewOnly": int(flagged["Flag_PriceMetricIQR"].sum()),
        "ClosingDatesAfterCoverage_ReviewOnly": int(flagged["Review_CloseDateAfterCoverage"].sum()),
    }
    for metric, value in stats_before.items():
        comparison[f"{metric}_Before"] = value
    for metric, value in stats_after.items():
        comparison[f"{metric}_After"] = value

    print(f"All rows retained in flagged CSV: {before_count:,}")
    print(f"Filtered rows: {len(filtered):,}; excluded: {removed_count:,} "
          f"({comparison['ExcludedPercent']}%)")
    print(f"Price ratio — median before/after: "
          f"{stats_before['Median_PriceRatio']:.3f} / {stats_after['Median_PriceRatio']:.3f}")
    print(f"Saved Week 7 outputs to {OUTPUT}")
    del flagged, filtered
    gc.collect()
    return comparison


def write_report(comparisons):
    report_lines = [
        "# Week 7 — Outlier Detection and Data Quality",
        "",
        "## Method",
        "Applied a 1.5 × interquartile-range (IQR) rule independently to",
        "ClosePrice, LivingArea and DaysOnMarket in both MLS datasets.",
        "All observations are retained in the flagged CSVs, and the filtered",
        "CSVs exclude the union of the three required IQR flags and objectively",
        "invalid core numeric values. Missing closing prices in listings are",
        "retained because those properties may not have sold.",
        "",
        "I also calculated diagnostic IQR flags for PriceRatio and PricePerSqFt,",
        "1st/99th percentile flags, and a closing-date coverage flag. These are",
        "**review-only** and do not automatically exclude additional records.",
        "The current source coverage ends on April 30, 2026.",
        "",
        "## Before vs. after",
        "",
        "| Dataset | Initial records | Filtered records | Excluded | Excluded % |",
        "|---|---:|---:|---:|---:|",
    ]
    for c in comparisons:
        report_lines.append(
            f"| {c['Dataset'].title()} | {c['RowsBefore']:,} | {c['RowsAfter']:,} | "
            f"{c['RowsExcluded']:,} | {c['ExcludedPercent']:.2f}% |"
        )
    report_lines.extend(["", "### Median comparisons", "",
                         "| Dataset | Metric | Before | After |",
                         "|---|---|---:|---:|"])
    for c in comparisons:
        for metric in ["ClosePrice", "LivingArea", "DaysOnMarket", "PriceRatio", "PricePerSqFt"]:
            before = c[f"Median_{metric}_Before"]
            after = c[f"Median_{metric}_After"]
            report_lines.append(
                f"| {c['Dataset'].title()} | {metric} | {before:,.2f} | {after:,.2f} |"
            )
    report_lines.extend([
        "", "## Interpretation and limitations", "",
        "- IQR identifies unusual observations; it does not prove a record is wrong.",
        "- A single statewide IQR cutoff can disproportionately flag expensive",
        "  markets or legitimately large houses. Compare geographic/property-type",
        "  segments before using the filtered records for final Tableau dashboards.",
        "- Missing closing prices on the listing dataset are normal and are not",
        "  treated as zero or automatically excluded.",
        "- Very low positive sales prices can pass the IQR lower fence. Review",
        "  the percentile-tail flags and raw values before deciding additional rules.",
        "- Price-ratio and price-per-square-foot IQR flags were kept diagnostic",
        "  rather than automatically deleting homes based on derived metrics.",
        "- Preserve the original Week 6 CSVs and full Week 7 flagged datasets.",
        "",
    ])
    (OUTPUT / "week7_summary.md").write_text("\n".join(report_lines), encoding="utf-8")


def main():
    comparisons = [process_dataset(name, filename) for name, filename in FILES.items()]
    pd.DataFrame(comparisons).round(4).to_csv(
        OUTPUT / "week7_before_after_comparison.csv", index=False
    )
    write_report(comparisons)
    print("\nWEEK 7 COMPLETE. See week7_summary.md for the written comparison.")


if __name__ == "__main__":
    main()
