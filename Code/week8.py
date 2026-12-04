"""IDX Exchange — Week 8 Tableau MARKET dashboard preparation (LOCAL ONLY).

Place this file in: IDX Exchange/Code/week8_tableau_prep.py
Run from the project root:
    /usr/local/bin/python3 Code/week8_tableau_prep.py

Reads Week 7 county-aware filtered housing data, creates one slim, private,
transaction-level event CSV and monthly statewide QA totals. DOES NOT upload,
publish, edit, or overwrite Weeks 6–7 files.

Event semantics:
  Sold          -> month of CloseDate (sales, sales-based medians/averages)
  New Listing   -> month of ListingContractDate (new-listings count)

This lets Tableau calculate accurate medians after city/county/ZIP/subtype
filters. Do NOT take a median of pre-computed ZIP medians.

WARNING: MLS transaction data are confidential, including this derived file.
Never publish to Tableau Public without the data owner's explicit approval.
"""

from pathlib import Path
import re
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'data' / 'processed' / 'week7' / 'refined'
OUTPUT = ROOT / 'data' / 'processed' / 'week8'
OUTPUT.mkdir(parents=True, exist_ok=True)

START_DATE = pd.Timestamp('2024-01-01')
END_DATE = pd.Timestamp('2026-04-30')  # Last month in YOUR project; update if new months arrive.

INPUTS = {
    'Sold': SOURCE / 'sold_week7_county_filtered.csv',
    'New Listing': SOURCE / 'listings_week7_county_filtered.csv',
}

# Prefer the MLS's postal-code field if present.
GEOGRAPHY = {
    'County': ['CountyOrParish', 'County'],
    'City': ['City'],
    'ZipCode': ['PostalCode', 'ZipCode', 'ZIPCode', 'ZIP'],
    'PropertySubType': ['PropertySubType'],
}


def load_minimal(path, event_type):
    if not path.exists():
        raise FileNotFoundError(
            f'Missing {path}\nRun Code/week7.py then Code/week7_refined.py first.'
        )
    headers = pd.read_csv(path, nrows=0).columns.tolist()
    date_field = 'CloseDate' if event_type == 'Sold' else 'ListingContractDate'
    required = [date_field]
    if event_type == 'Sold':
        required.append('ClosePrice')
    missing = [x for x in required if x not in headers]
    if missing:
        raise ValueError(f'{path.name}: required columns missing: {missing}')
    names = set(required + ['DaysOnMarket', 'CloseToOriginalListRatio', 'PriceRatio',
                            'PriceRatio_TrimmedP01P99', 'ListingKey'])
    for alternatives in GEOGRAPHY.values():
        names.update(alternatives)
    usecols = [x for x in headers if x in names]
    df = pd.read_csv(path, usecols=usecols, low_memory=False,
                     dtype={x: 'string' for x in ['PostalCode', 'ZipCode', 'ZIPCode', 'ZIP'] if x in usecols})
    return df, date_field


def pick_column(df, alternatives):
    for name in alternatives:
        if name in df.columns:
            return df[name]
    return pd.Series(pd.NA, index=df.index, dtype='string')


def geography_column(df, name):
    values = pick_column(df, GEOGRAPHY[name]).astype('string').str.strip()
    if name == 'ZipCode':
        # Preserve five digits; drop ZIP+4. Missing or unusual codes stay missing.
        return values.str.extract(r'(\d{5})', expand=False)
    return values.where(values.ne(''), pd.NA)


def to_finite(series):
    vals = pd.to_numeric(series, errors='coerce').astype('float64')
    return vals.where(np.isfinite(vals))


def create_events(event_type, path):
    src, date_field = load_minimal(path, event_type)
    n_source = len(src)
    dates = pd.to_datetime(src[date_field], errors='coerce', format='mixed')
    valid_dates = dates.notna() & dates.between(START_DATE, END_DATE)
    no_date = int(dates.isna().sum())
    outside = int((dates.notna() & ~dates.between(START_DATE, END_DATE)).sum())
    data = src.loc[valid_dates].copy()
    d = dates.loc[valid_dates]

    # Keep one event per source record; do not silently de-duplicate MLS history.
    # These are transaction-level data and require careful privacy handling.
    if 'ListingKey' in data.columns:
        dup_keys = int(data['ListingKey'].notna().sum() - data['ListingKey'].dropna().nunique())
    else:
        dup_keys = None

    out = pd.DataFrame(index=data.index)
    out['EventType'] = event_type
    out['EventDate'] = d.dt.strftime('%Y-%m-%d')
    out['EventMonth'] = d.dt.to_period('M').dt.to_timestamp().dt.strftime('%Y-%m-%d')
    for field in GEOGRAPHY:
        out[field] = geography_column(data, field)
    out['EventCount'] = 1

    if event_type == 'Sold':
        out['ClosePrice'] = to_finite(data['ClosePrice'])
        out['DaysOnMarket'] = to_finite(data['DaysOnMarket']) if 'DaysOnMarket' in data else np.nan
        ratio_name = ('CloseToOriginalListRatio' if 'CloseToOriginalListRatio' in data
                      else 'PriceRatio')
        out['CloseToOriginalListRatio'] = to_finite(data[ratio_name]) if ratio_name in data else np.nan
        if 'PriceRatio_TrimmedP01P99' in data:
            out['PriceRatioTrimmedP01P99'] = to_finite(data['PriceRatio_TrimmedP01P99'])
        else:
            ratios = out['CloseToOriginalListRatio']
            positive = ratios[ratios > 0].dropna()
            if len(positive):
                lower, upper = positive.quantile([0.01, 0.99])
                out['PriceRatioTrimmedP01P99'] = ratios.where(ratios.between(lower, upper))
            else:
                out['PriceRatioTrimmedP01P99'] = np.nan
    else:
        # An unsold listing should contribute to New Listings only,
        # never to medians or sales totals.
        for metric in ('ClosePrice', 'DaysOnMarket', 'CloseToOriginalListRatio',
                       'PriceRatioTrimmedP01P99'):
            out[metric] = np.nan

    # Consistent column order, suitable for one Tableau data source.
    out = out[['EventType', 'EventDate', 'EventMonth', 'County', 'City', 'ZipCode',
               'PropertySubType', 'EventCount', 'ClosePrice', 'DaysOnMarket',
               'CloseToOriginalListRatio', 'PriceRatioTrimmedP01P99']]
    print(f'{event_type}: read {n_source:,}, kept {len(out):,}, '
          f'missing event date {no_date:,}, outside project date range {outside:,}')
    if dup_keys:
        print(f'  NOTE: {dup_keys:,} repeated non-null ListingKey values among retained events. '
              'Check MLS extract semantics before treating records as unique listings.')
    return out, {
        'Dataset': event_type,
        'InputRows': n_source,
        'OutputEventRows': len(out),
        'MissingEventDate': no_date,
        'DateOutsideProjectRange': outside,
        'RepeatedListingKeyRows_Diagnostic': dup_keys,
        'MissingCounty': int(out['County'].isna().sum()),
        'MissingCity': int(out['City'].isna().sum()),
        'MissingZip': int(out['ZipCode'].isna().sum()),
    }


def make_monthly_audit(events):
    # For validation only: use the transaction-level event CSV in Tableau so
    # county/ZIP/subtype filters recompute correct MEDIAN and AVG values.
    sold = events[events['EventType'].eq('Sold')]
    listings = events[events['EventType'].eq('New Listing')]
    sold_month = (sold.groupby('EventMonth', dropna=False)
                  .agg(ClosedSales=('EventCount', 'sum'),
                       MedianClosePrice=('ClosePrice', 'median'),
                       AvgDaysOnMarket=('DaysOnMarket', 'mean'),
                       MedianCloseOriginalRatio=('CloseToOriginalListRatio', 'median'),
                       TrimmedAverageCloseOriginalRatio=('PriceRatioTrimmedP01P99', 'mean'))
                  .reset_index())
    list_month = (listings.groupby('EventMonth', dropna=False)
                  .agg(NewListings=('EventCount', 'sum')).reset_index())
    audit = sold_month.merge(list_month, on='EventMonth', how='outer').sort_values('EventMonth')
    for c in ('NewListings', 'ClosedSales'):
        audit[c] = audit[c].fillna(0).astype('int64')
    assert int(audit['ClosedSales'].sum()) == len(sold)
    assert int(audit['NewListings'].sum()) == len(listings)
    return audit


def main():
    chunks, diagnostics = [], []
    for event_type, path in INPUTS.items():
        df, report = create_events(event_type, path)
        chunks.append(df)
        diagnostics.append(report)
    events = pd.concat(chunks, ignore_index=True)
    audit = make_monthly_audit(events)
    events_path = OUTPUT / 'week8_market_events_PRIVATE.csv'
    events.to_csv(events_path, index=False)
    audit.to_csv(OUTPUT / 'week8_monthly_QA_PRIVATE.csv', index=False)
    pd.DataFrame(diagnostics).to_csv(OUTPUT / 'week8_source_QA_PRIVATE.csv', index=False)
    print('\nWEEK 8 DATA PREPARATION COMPLETE')
    print(f'Tableau source: {events_path}')
    print(f'Total events: {len(events):,}')
    print('Use the event file as the Tableau data source; monthly QA is for validation only.')
    print('PRIVACY: Work locally. Do not upload these confidential MLS-derived files to Tableau Public.')


if __name__ == '__main__':
    main()
