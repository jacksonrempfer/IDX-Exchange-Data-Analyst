"""IDX Exchange | Week 7 optional refinements for defensible market reporting.

Run AFTER the original Code/week7.py. Does not overwrite any Week 6 or
original Week 7 outputs. New artifacts live in data/processed/week7/refined/.

Two transparent analysis choices:
  1. County-specific Tukey 1.5*IQR fences for ClosePrice, LivingArea, and
     DaysOnMarket. Fall back to the statewide fence for missing counties,
     fewer than MIN_LOCAL_VALID observations, or zero-IQR groups.
  2. A 1st-to-99th percentile TRIMMED sale/list-price ratio for reporting.
     Trimming removes the extreme ratio from the AVERAGE only, never a whole
     property record. Raw ratio and median are retained and shown.

These are candidate analytical treatments, not proof that an unusual sale is
invalid. Review local exclusions and sensitivity before using in dashboards.
MLS inputs are confidential; keep raw/row-level outputs private.
"""
from pathlib import Path
import gc
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WEEK6 = ROOT / 'data' / 'processed' / 'week6'
WEEK7 = ROOT / 'data' / 'processed' / 'week7'
OUT = WEEK7 / 'refined'
OUT.mkdir(parents=True, exist_ok=True)

DATASETS = ('sold', 'listings')
METRICS = ('ClosePrice', 'LivingArea', 'DaysOnMarket')
MIN_LOCAL_VALID = 100
MULTIPLIER = 1.5
RATIO_LOW_QUANTILE = 0.01
RATIO_HIGH_QUANTILE = 0.99


def as_finite_numeric(series):
    n = pd.to_numeric(series, errors='coerce').astype('float64')
    return n.where(np.isfinite(n), np.nan)


def local_iqr(df, col):
    """Return outlier flag, per-county threshold table, and fallback count."""
    values = as_finite_numeric(df[col])
    valid = values.dropna()
    if valid.empty:
        raise ValueError(f'No valid values found for {col}')
    state_q1, state_q3 = valid.quantile([0.25, 0.75])
    state_iqr = state_q3 - state_q1

    county = df['CountyOrParish'].astype('string').str.strip()
    county = county.where(county.notna() & county.ne(''), pd.NA)
    work = pd.DataFrame({'county': county, 'value': values}, index=df.index)
    groups = work.groupby('county', dropna=False)['value']

    counts = groups.transform('count')
    local_q1 = groups.transform('quantile', 0.25)
    local_q3 = groups.transform('quantile', 0.75)
    valid_local = (county.notna() & (counts >= MIN_LOCAL_VALID) &
                   ((local_q3 - local_q1) > 0))
    q1 = local_q1.where(valid_local, state_q1)
    q3 = local_q3.where(valid_local, state_q3)
    iqr = q3 - q1
    lower = q1 - MULTIPLIER * iqr
    upper = q3 + MULTIPLIER * iqr
    flags = (values.notna() & ((values < lower) | (values > upper))).fillna(False)

    # Store thresholds per county (not per row) for reproducibility.
    summary = (groups.agg(ValidObservations='count', Q1=lambda x: x.quantile(.25),
                          Q3=lambda x: x.quantile(.75))
               .reset_index().rename(columns={'county': 'CountyOrParish'}))
    local_eligible = (summary['CountyOrParish'].notna() &
                      (summary['ValidObservations'] >= MIN_LOCAL_VALID) &
                      ((summary['Q3'] - summary['Q1']) > 0))
    summary['ThresholdSource'] = np.where(local_eligible, 'County', 'Statewide fallback')
    summary['AppliedQ1'] = summary['Q1'].where(local_eligible, state_q1)
    summary['AppliedQ3'] = summary['Q3'].where(local_eligible, state_q3)
    summary['IQR'] = summary['AppliedQ3'] - summary['AppliedQ1']
    summary['LowerFence'] = summary['AppliedQ1'] - MULTIPLIER * summary['IQR']
    summary['UpperFence'] = summary['AppliedQ3'] + MULTIPLIER * summary['IQR']
    summary['Metric'] = col
    summary['StatewideQ1'] = state_q1
    summary['StatewideQ3'] = state_q3
    summary['MinValidForCounty'] = MIN_LOCAL_VALID
    return flags.astype(bool), summary, int((~valid_local).sum())


def median_or_nan(values):
    valid = as_finite_numeric(values)
    return float(valid.median()) if valid.notna().any() else np.nan


def mean_or_nan(values):
    valid = as_finite_numeric(values)
    return float(valid.mean()) if valid.notna().any() else np.nan


def build_report(df, keep, name, global_comparison):
    final = df.loc[keep]
    raw_ratio = as_finite_numeric(final['PriceRatio'])
    eligible_ratio = raw_ratio[(raw_ratio > 0) & raw_ratio.notna()]
    if eligible_ratio.empty:
        low, high = np.nan, np.nan
        trim = pd.Series(np.nan, index=final.index)
    else:
        low, high = eligible_ratio.quantile([RATIO_LOW_QUANTILE, RATIO_HIGH_QUANTILE])
        trim = raw_ratio.where(raw_ratio.ge(low) & raw_ratio.le(high) & raw_ratio.gt(0))

    # Keep original ratio metrics untouched. The revised averages use this
    # separately named field so the transformation is never hidden.
    df['PriceRatio_TrimmedP01P99'] = np.nan
    df.loc[keep, 'PriceRatio_TrimmedP01P99'] = trim
    df['CloseToOriginalListRatio_TrimmedP01P99'] = df['PriceRatio_TrimmedP01P99']
    global_row = global_comparison.loc[global_comparison['Dataset'] == name].iloc[0]

    return {
        'Dataset': name,
        'RowsOriginal': len(df),
        'RowsStatewideIQR': int(global_row['RowsAfter']),
        'RowsCountyIQR': int(keep.sum()),
        'StatewideExcludedPercent': float(global_row['ExcludedPercent']),
        'CountyExcludedPercent': round(100 * (~keep).mean(), 2),
        'MedianClosePrice_Original': median_or_nan(df['ClosePrice']),
        'MedianClosePrice_StatewideIQR': float(global_row['Median_ClosePrice_After']),
        'MedianClosePrice_CountyIQR': median_or_nan(final['ClosePrice']),
        'MedianDaysOnMarket_Original': median_or_nan(df['DaysOnMarket']),
        'MedianDaysOnMarket_CountyIQR': median_or_nan(final['DaysOnMarket']),
        'MedianPriceRatio_Original': median_or_nan(df['PriceRatio']),
        'MedianPriceRatio_CountyIQR': median_or_nan(raw_ratio),
        'RawMeanPriceRatio_CountyIQR_Diagnostic': mean_or_nan(raw_ratio),
        'TrimmedMeanPriceRatio_CountyIQR': mean_or_nan(trim),
        'TrimP01Cutoff': float(low),
        'TrimP99Cutoff': float(high),
        'PositivePriceRatioObservations': int(len(eligible_ratio)),
        'PriceRatioObservationsUsedForTrimmedMean': int(trim.notna().sum()),
    }


def process(name, comparison):
    source = WEEK6 / f'{name}_week6.csv'
    baseline = WEEK7 / f'{name}_week7_flagged.csv'
    if not source.exists() or not baseline.exists():
        raise FileNotFoundError(
            f'Missing {source if not source.exists() else baseline}. '
            'Run Code/week6_complete.py and Code/week7.py first.'
        )
    print(f'\nProcessing {name.upper()} — county-specific IQR and trimmed ratio...')
    df = pd.read_csv(source, low_memory=False)
    required = ['CountyOrParish', 'PriceRatio', *METRICS]
    for col in required:
        if col not in df:
            raise KeyError(f'{source.name} is missing {col}')

    # Match baseline Week 7 row ordering before comparing exclusion percentages.
    baseline_cols = ['CountyOrParish', 'ExcludeFromWeek7Filtered']
    if 'ListingKey' in df.columns:
        baseline_cols.append('ListingKey')
    base = pd.read_csv(baseline, usecols=baseline_cols, low_memory=False)
    if len(base) != len(df):
        raise ValueError('Week 7 baseline and Week 6 file have different row counts.')
    if 'ListingKey' in baseline_cols:
        a = df['ListingKey'].astype('string').fillna('__NA__')
        b = base['ListingKey'].astype('string').fillna('__NA__')
        if not a.equals(b):
            raise ValueError('Week 7 baseline rows are not in the same order as Week 6.')

    threshold_tables = []
    for col in METRICS:
        flag, threshold_table, fallback_count = local_iqr(df, col)
        df[f'IQR_County_{col}'] = flag.values
        threshold_table['Dataset'] = name
        threshold_tables.append(threshold_table)
        print(f'  {col}: {int(flag.sum()):,} flagged; '
              f'{fallback_count:,} records use statewide fallback thresholds')

    # Apply only definite invalid values + 3 local IQR criteria.
    price = as_finite_numeric(df['ClosePrice'])
    area = as_finite_numeric(df['LivingArea'])
    dom = as_finite_numeric(df['DaysOnMarket'])
    invalid = ((price.notna() & (price <= 0)) |
               (area.notna() & (area <= 0)) |
               (dom.notna() & (dom < 0)))
    if name == 'sold':
        invalid |= price.isna()
    # Missing ClosePrice on a listing is expected and is not excluded.
    any_iqr = df[[f'IQR_County_{x}' for x in METRICS]].any(axis=1)
    df['Flag_CountyCoreIQR'] = any_iqr
    df['Flag_CountyBusinessRule'] = invalid.fillna(False)
    df['ExcludeFromCountyFiltered'] = (any_iqr | invalid).astype(bool)
    keep = ~df['ExcludeFromCountyFiltered']

    report = build_report(df, keep, name, comparison)
    # Within each county, compare original statewide and new county-specific
    # rules; both count the SAME source rows.
    county = df['CountyOrParish'].astype('string').fillna('[missing county]')
    exclusion = pd.DataFrame({
        'CountyOrParish': county,
        'StatewideExcluded': base['ExcludeFromWeek7Filtered'].astype(bool).values,
        'CountyExcluded': df['ExcludeFromCountyFiltered'].values,
    })
    county_report = (exclusion.groupby('CountyOrParish', dropna=False)
                     .agg(OriginalRows=('StatewideExcluded', 'size'),
                          StatewideExcluded=('StatewideExcluded', 'sum'),
                          CountyExcluded=('CountyExcluded', 'sum'))
                     .reset_index())
    county_report['Dataset'] = name
    county_report['StatewideExcludedPercent'] = (100 * county_report['StatewideExcluded'] / county_report['OriginalRows']).round(2)
    county_report['CountyExcludedPercent'] = (100 * county_report['CountyExcluded'] / county_report['OriginalRows']).round(2)

    # These files are an ALTERNATIVE sample. Original Week 6/7 data stays unchanged.
    pd.concat(threshold_tables, ignore_index=True).to_csv(
        OUT / f'{name}_county_iqr_thresholds.csv', index=False)
    county_report.to_csv(OUT / f'{name}_county_comparison.csv', index=False)
    audit_cols = ([c for c in ['ListingKey', 'CountyOrParish'] if c in df.columns] +
                  [f'IQR_County_{c}' for c in METRICS] +
                  ['Flag_CountyCoreIQR', 'Flag_CountyBusinessRule',
                   'ExcludeFromCountyFiltered', 'PriceRatio_TrimmedP01P99'])
    df[audit_cols].to_csv(OUT / f'{name}_county_iqr_audit.csv', index=False)
    df.loc[keep].to_csv(OUT / f'{name}_week7_county_filtered.csv', index=False)
    print(f'  Statewide filtered rows: {report["RowsStatewideIQR"]:,}')
    print(f'  County-aware filtered rows: {report["RowsCountyIQR"]:,}')
    print(f'  Trimmed mean price ratio: {report["TrimmedMeanPriceRatio_CountyIQR"]:.3f}')
    del df, base, exclusion, county, county_report
    gc.collect()
    return report


def main():
    comp_path = WEEK7 / 'week7_before_after_comparison.csv'
    if not comp_path.exists():
        raise FileNotFoundError('Run Code/week7.py before this refinement script.')
    comp = pd.read_csv(comp_path)
    result = [process(name, comp) for name in DATASETS]
    out = pd.DataFrame(result)
    out.to_csv(OUT / 'week7_refined_comparison.csv', index=False)

    lines = [
        '# Week 7 — Refined Analysis (Presentation Notes)', '',
        '## Why an additional analysis?',
        'The original statewide IQR results remain preserved. County-aware IQR',
        'is an alternative scenario that avoids applying one statewide cutoff',
        'to every California county. County cutoffs still may flag legitimate',
        'properties, so exclusions must be interpreted cautiously.', '',
        'The original mean of the sale/original-list ratio is distorted by',
        'extreme data values. For reporting, we calculate a separately labeled',
        '**1st–99th percentile trimmed mean** among positive finite ratios',
        'in the county-aware filtered sample. Outlying ratio values are omitted',
        'from that AVERAGE only; property records are not deleted for this reason.', '',
        '## Filter comparison', '',
        '| Dataset | Original | Statewide-IQR kept | County-IQR kept | Statewide excluded | County excluded |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for row in result:
        lines.append(
            f'| {row["Dataset"].title()} | {row["RowsOriginal"]:,} | '
            f'{row["RowsStatewideIQR"]:,} | {row["RowsCountyIQR"]:,} | '
            f'{row["StatewideExcludedPercent"]:.2f}% | '
            f'{row["CountyExcludedPercent"]:.2f}% |')
    lines.extend(['', '## Price ratio after county-aware filtering', '',
                  '| Dataset | Raw mean (diagnostic) | Median | Trimmed mean (1st–99th percentiles) |',
                  '|---|---:|---:|---:|'])
    for row in result:
        lines.append(
            f'| {row["Dataset"].title()} | '
            f'{row["RawMeanPriceRatio_CountyIQR_Diagnostic"]:.3f} | '
            f'{row["MedianPriceRatio_CountyIQR"]:.3f} | '
            f'{row["TrimmedMeanPriceRatio_CountyIQR"]:.3f} |')
    lines.extend([
        '', '## Important limitations',
        '- These are alternative analytical samples; do not describe flagged records as confirmed errors.',
        '- County-aware thresholds are used when a county has at least 100 nonmissing',
        '  observations for a metric and nonzero IQR; otherwise statewide thresholds are used.',
        '- Listings without a ClosePrice are retained, not treated as zero.',
        '- Use the **trimmed** ratio measure under its honest label, not as an',
        '  unqualified average ratio; the original mean remains available for audit.',
        '- Compare county exclusion rates and retain original Week 7 data for',
        '  reproducibility; these refinements do not overwrite that work.',
        '- MLS data are confidential. Do not publish row-level data to Tableau Public.',
        '',
    ])
    (OUT / 'week7_refined_presentation_notes.md').write_text('\n'.join(lines), encoding='utf-8')
    print('\nREFINED WEEK 7 ANALYSIS COMPLETE.')
    print('Open Code/week7_refined_review.ipynb and Run All after this script finishes.')
    print('Outputs:', OUT)


if __name__ == '__main__':
    main()
