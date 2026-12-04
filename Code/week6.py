from pathlib import Path
from urllib.request import Request, urlopen
import shutil

import numpy as np
import pandas as pd
import geopandas as gpd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "processed" / "week4"
OUTPUT = ROOT / "data" / "processed" / "week6"
EXTERNAL = ROOT / "data" / "external"
DISTRICT_FILE = EXTERNAL / "california_school_district_areas_2024_25.geojson"

# California Department of Education, School District Areas 2024–25.
# https://data.ca.gov/dataset/california-school-district-areas-2024-25
DISTRICT_URL = (
    "https://gis.data.ca.gov/api/download/v1/items/"
    "b0e3b936426a47ce9d9a2e77e2bb86cc/geojson?layers=0"
)

DATE_COLUMNS = ["CloseDate", "PurchaseContractDate", "ListingContractDate"]
NUMERIC_COLUMNS = [
    "ClosePrice", "OriginalListPrice", "LivingArea", "DaysOnMarket"
]
METRIC_COLUMNS = [
    "PriceRatio", "PricePerSqFt", "DaysOnMarket", "Year", "Month", "YrMo",
    "CloseToOriginalListRatio", "ListingToContractDays", "ContractToCloseDays",
]
SCHOOL_COLUMNS = [
    "SchoolDistrictElementary", "SchoolDistrictHigh", "SchoolDistrictUnified",
]

OUTPUT.mkdir(parents=True, exist_ok=True)
EXTERNAL.mkdir(parents=True, exist_ok=True)


def load_school_districts():
    """Read the public district polygons; ensure WGS84 for lon/lat points."""
    if not DISTRICT_FILE.exists():
        print("Downloading public California school-district boundaries...")
        req = Request(DISTRICT_URL, headers={"User-Agent": "Mozilla/5.0"})
        temp_path = DISTRICT_FILE.with_suffix(".download")
        try:
            with urlopen(req, timeout=180) as response, temp_path.open("wb") as f:
                shutil.copyfileobj(response, f)
            temp_path.replace(DISTRICT_FILE)
        except Exception as exc:
            temp_path.unlink(missing_ok=True)
            raise RuntimeError(
                "The public district-boundary download failed. Download the "
                "GeoJSON from https://data.ca.gov/dataset/"
                "california-school-district-areas-2024-25 and save it as "
                f"{DISTRICT_FILE} before rerunning."
            ) from exc

    districts = gpd.read_file(DISTRICT_FILE)
    required = {"DistrictName", "DistrictType", "geometry"}
    missing = required.difference(districts.columns)
    if missing:
        raise ValueError(f"School-district data is missing these columns: {missing}")
    if districts.crs is None:
        raise ValueError("School-district boundaries have no CRS; cannot match coordinates safely")

    districts = districts[["DistrictName", "DistrictType", "geometry"]].copy()
    districts = districts.dropna(subset=["DistrictName", "DistrictType", "geometry"])
    districts = districts.to_crs("EPSG:4326")

    # One property can legitimately be in BOTH an elementary and a high-school
    # district. Keep separate columns to avoid duplicating housing records.
    types = districts["DistrictType"].astype(str).str.lower()
    districts["DistrictGroup"] = np.select(
        [
            types.str.contains("unified", regex=False),
            types.str.contains(r"elementary|primary", regex=True),
            types.str.contains(r"high|secondary", regex=True),
        ],
        ["Unified", "Elementary", "High"],
        default="Other",
    )
    if (districts["DistrictGroup"] == "Other").any():
        unknown = districts.loc[
            districts["DistrictGroup"] == "Other", "DistrictType"
        ].unique().tolist()
        print("Note: unclassified district types:", unknown)
    print(f"Loaded {len(districts):,} school-district boundary polygons")
    return districts


def add_school_districts(df, districts, name, batch_size=50_000):
    """Assign schools locally with a point-in-polygon spatial join.

    Process points in batches to limit memory use with ~1 million MLS records.
    A property may have both an elementary and a high district, so each gets
    its own column. If a point touches overlapping districts within one type,
    retain both names joined by ' | ' instead of silently discarding a match.
    """
    if not {"Latitude", "Longitude"}.issubset(df.columns):
        raise KeyError("Both Latitude and Longitude are required for Week 6 school districts")

    df = df.copy()
    lat = pd.to_numeric(df["Latitude"], errors="coerce")
    lon = pd.to_numeric(df["Longitude"], errors="coerce")

    # Use a broad California bounding box for quick sanity screening.
    valid = lat.between(32.0, 42.1) & lon.between(-124.6, -114.0)
    valid_indices = np.flatnonzero(valid.to_numpy())

    for column in SCHOOL_COLUMNS:
        df[column] = pd.Series(pd.NA, index=df.index, dtype="string")

    for start in range(0, len(valid_indices), batch_size):
        indices = valid_indices[start:start + batch_size]
        points = gpd.GeoDataFrame(
            {"_row": indices},
            geometry=gpd.points_from_xy(lon.iloc[indices], lat.iloc[indices]),
            crs="EPSG:4326",
        )
        matches = gpd.sjoin(
            points,
            districts[["DistrictName", "DistrictGroup", "geometry"]],
            how="inner",
            predicate="within",
        )

        for group in ("Elementary", "High", "Unified"):
            selected = matches.loc[
                matches["DistrictGroup"].eq(group), ["_row", "DistrictName"]
            ].drop_duplicates()
            if selected.empty:
                continue
            names = selected.groupby("_row")["DistrictName"].agg(
                lambda values: " | ".join(sorted(set(values.astype(str))))
            )
            df.loc[names.index, f"SchoolDistrict{group}"] = names.to_numpy()

        print(
            f"{name}: school district lookup "
            f"{min(start + batch_size, len(valid_indices)):,}/{len(valid_indices):,} "
            "valid-coordinate records"
        )

    # Handy single field for dashboard filters; keep the three distinct columns
    # because elementary and high-school boundaries can overlap.
    df["SchoolDistrict"] = (
        df["SchoolDistrictUnified"]
        .fillna(df["SchoolDistrictElementary"])
        .fillna(df["SchoolDistrictHigh"])
    )
    print(
        f"{name}: {df['SchoolDistrict'].notna().sum():,} matched district "
        f"locations out of {len(valid_indices):,} valid-coordinate records"
    )
    return df


def create_metrics(df, name):
    """Create Week 6 market metrics without deleting housing records."""
    print(f"\nProcessing {name.upper()} data...")
    df = df.copy()
    for col in DATE_COLUMNS:
        df[col] = pd.to_datetime(df[col], errors="coerce", format="mixed")
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Invalid denominators should not create infinite or misleading ratios.
    df["PriceRatio"] = np.where(
        (df["ClosePrice"] > 0) & (df["OriginalListPrice"] > 0),
        df["ClosePrice"] / df["OriginalListPrice"],
        np.nan,
    )
    df["PricePerSqFt"] = np.where(
        (df["ClosePrice"] > 0) & (df["LivingArea"] > 0),
        df["ClosePrice"] / df["LivingArea"],
        np.nan,
    )
    df["DaysOnMarket"] = df["DaysOnMarket"].where(df["DaysOnMarket"] >= 0)

    # Handbook specifies CloseDate. Listing records without a CloseDate will
    # correctly show null Year/Month/YrMo; do not invent a closing date.
    df["Year"] = df["CloseDate"].dt.year
    df["Month"] = df["CloseDate"].dt.month
    df["YrMo"] = df["CloseDate"].dt.strftime("%Y-%m")
    df["CloseToOriginalListRatio"] = df["PriceRatio"]

    df["ListingToContractDays"] = (
        df["PurchaseContractDate"] - df["ListingContractDate"]
    ).dt.days
    df["ListingToContractDays"] = df["ListingToContractDays"].where(
        df["ListingToContractDays"] >= 0
    )

    df["ContractToCloseDays"] = (
        df["CloseDate"] - df["PurchaseContractDate"]
    ).dt.days
    df["ContractToCloseDays"] = df["ContractToCloseDays"].where(
        df["ContractToCloseDays"] >= 0
    )
    return df


def create_summary(df, name, group_column):
    """Save segment-level market results with median (outlier-resistant) ratios."""
    summary = (
        df.groupby(group_column, dropna=False)
        .agg(
            ListingCount=("ListingKey", "size"),
            MedianClosePrice=("ClosePrice", "median"),
            MedianPriceRatio=("PriceRatio", "median"),
            MedianPricePerSqFt=("PricePerSqFt", "median"),
            AverageDaysOnMarket=("DaysOnMarket", "mean"),
            AverageListingToContractDays=("ListingToContractDays", "mean"),
            AverageContractToCloseDays=("ContractToCloseDays", "mean"),
        )
        .reset_index()
    )
    summary.round(2).to_csv(
        OUTPUT / f"{name}_by_{group_column}.csv", index=False
    )
    print(f"Saved {name} summary by {group_column}")
    return summary


def save_validation(df, name, original_count):
    """Record metric completeness and check that no source rows were lost."""
    if len(df) != original_count:
        raise AssertionError(
            f"Row count changed for {name}: {original_count:,} -> {len(df):,}"
        )
    columns = METRIC_COLUMNS + SCHOOL_COLUMNS + ["SchoolDistrict"]
    report = pd.DataFrame([
        {
            "Column": col,
            "PopulatedRows": int(df[col].notna().sum()),
            "MissingRows": int(df[col].isna().sum()),
            "PercentPopulated": round(100 * df[col].notna().mean(), 2),
        }
        for col in columns
    ])
    report.to_csv(OUTPUT / f"{name}_week6_validation.csv", index=False)
    print(f"Rows preserved: {len(df):,}; columns: {len(df.columns)}")
    print(report.to_string(index=False))


def main():
    files = {
        "sold": "sold_cleaned.csv",
        "listings": "listings_cleaned.csv",
    }
    segments = [
        "PropertyType", "PropertySubType", "CountyOrParish", "MLSAreaMajor",
        "ListOfficeName", "BuyerOfficeName", "SchoolDistrict",
    ]
    sample_columns = [
        "ListingKey", "ClosePrice", "OriginalListPrice", "PriceRatio",
        "PricePerSqFt", "DaysOnMarket", "Year", "Month", "YrMo",
        "CloseToOriginalListRatio", "ListingToContractDays",
        "ContractToCloseDays", "Latitude", "Longitude",
        "SchoolDistrictElementary", "SchoolDistrictHigh",
        "SchoolDistrictUnified", "SchoolDistrict",
    ]

    # Download/load only PUBLIC geographic boundaries, not MLS data.
    districts = load_school_districts()

    for name, filename in files.items():
        path = SOURCE / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing input: {path}")
        df = pd.read_csv(path, low_memory=False)
        original_count = len(df)
        df = create_metrics(df, name)
        df = add_school_districts(df, districts, name)

        # Save after geographic enrichment so it appears in the final CSV.
        df.to_csv(OUTPUT / f"{name}_week6.csv", index=False)
        save_validation(df, name, original_count)

        for segment in segments:
            if segment in df.columns:
                create_summary(df, name, segment)

        df[sample_columns].head(20).to_csv(
            OUTPUT / f"{name}_metrics_sample.csv", index=False
        )

    print("\nWeek 6 complete: engineered metrics, school districts, validation, summaries")


if __name__ == "__main__":
    main()
