import os
import math
import requests
import pandas as pd
import numpy as np

# Approximate coordinates for Micron Clay Megafab (White Pine Commerce Park, NY)
MICRON_LAT = 43.1895
MICRON_LON = -76.1430

# Core Central NY / Micron Corridor ZIP codes (Onondaga + Oswego Counties)
# Format: zip_code: (county, town_label, approx_lat, approx_lon)
CNY_ZIPS = {
    "13041": ("Onondaga", "Clay / North Syracuse", 43.1537, -76.1408),
    "13090": ("Onondaga", "Liverpool / Clay", 43.1337, -76.2108),
    "13088": ("Onondaga", "Liverpool", 43.1065, -76.2177),
    "13027": ("Onondaga", "Baldwinsville", 43.1587, -76.3327),
    "13039": ("Onondaga", "Cicero", 43.1731, -76.1180),
    "13029": ("Onondaga", "Brewerton", 43.2370, -76.1424),
    "13036": ("Oswego", "Central Square", 43.2856, -76.1469),
    "13135": ("Oswego", "Phoenix / Schroeppel", 43.2312, -76.2999),
    "13069": ("Oswego", "Fulton", 43.3228, -76.4172),
    "13126": ("Oswego", "Oswego", 43.4553, -76.5105),
    "13031": ("Onondaga", "Camillus", 43.0392, -76.3052),
    "13057": ("Onondaga", "East Syracuse", 43.0642, -76.0713),
    "13066": ("Onondaga", "Fayetteville", 43.0298, -76.0046),
    "13104": ("Onondaga", "Manlius", 43.0012, -75.9777),
    "13202": ("Onondaga", "Syracuse (Downtown)", 43.0481, -76.1474),
    "13203": ("Onondaga", "Syracuse (Northside)", 43.0617, -76.1355),
    "13204": ("Onondaga", "Syracuse (Westside/Tipp Hill)", 43.0470, -76.1830),
    "13205": ("Onondaga", "Syracuse (Valley)", 43.0080, -76.1440),
    "13206": ("Onondaga", "Syracuse (Eastwood)", 43.0715, -76.1055),
    "13208": ("Onondaga", "Syracuse (Northside/Lyncourt)", 43.0812, -76.1430),
    "13210": ("Onondaga", "Syracuse (University/Westcott)", 43.0362, -76.1260),
    "13212": ("Onondaga", "North Syracuse / Mattydale", 43.1184, -76.1433),
    "13214": ("Onondaga", "DeWitt", 43.0428, -76.0680),
    "13215": ("Onondaga", "Onondaga Hill", 43.0031, -76.2085),
    "13219": ("Onondaga", "Solvay / Westvale", 43.0537, -76.2280),
    "13224": ("Onondaga", "Syracuse (Meadowbrook)", 43.0376, -76.1016),
}

ACS_YEAR = 2024
CENSUS_VARS = {
    "B01003_001E": "total_pop",
    "B19013_001E": "median_income",
    "B25077_001E": "median_home_value",
    "B25064_001E": "median_gross_rent",
    "B25002_001E": "total_housing_units",
    "B25002_003E": "vacant_units",
    "B25003_002E": "owner_occ_units",
    "B25003_003E": "renter_occ_units",
}


def haversine_miles(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 3958.8
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def fetch_census_acs(zip_codes: list[str], year: int = ACS_YEAR) -> pd.DataFrame:
    vars_str = ",".join(CENSUS_VARS.keys())
    zips_str = ",".join(zip_codes)
    api_key = os.getenv("CENSUS_API_KEY", "ea7a80da64fed6aea6515ce3a53967648b330ba8")

    for yr in (year, 2023, 2022):
        url = f"https://api.census.gov/data/{yr}/acs/acs5"
        params = {
            "get": f"NAME,{vars_str}",
            "for": f"zip code tabulation area:{zips_str}",
            "key": api_key,
        }
        resp = requests.get(
            url,
            params=params,
            headers={"User-Agent": "CNY-Market-Scorer/1.0"},
            timeout=30,
        )

        content_type = resp.headers.get("Content-Type", "")
        if resp.status_code == 200 and "json" in content_type.lower() and resp.text.strip():
            rows = resp.json()
            header, data = rows[0], rows[1:]
            df = pd.DataFrame(data, columns=header)
            df = df.rename(columns={**CENSUS_VARS, "zip code tabulation area": "zip_code"})
            for col in CENSUS_VARS.values():
                df[col] = pd.to_numeric(df[col], errors="coerce")
                df.loc[df[col] < 0, col] = np.nan
            df["acs_year"] = yr
            print(f"Loaded {len(df)} ZIP codes from Census ACS {yr}.")
            return df

        print(f"ACS {yr} returned HTTP {resp.status_code} ({content_type}): {resp.text[:200]}")

    raise RuntimeError("Could not fetch valid JSON from the Census ACS API (tried 2024, 2023, 2022).")


def min_max(series: pd.Series, invert: bool = False) -> pd.Series:
    s_min, s_max = series.min(), series.max()
    if pd.isna(s_min) or pd.isna(s_max) or s_max == s_min:
        return pd.Series(50.0, index=series.index)
    norm = (series - s_min) / (s_max - s_min)
    return (1.0 - norm) * 100.0 if invert else norm * 100.0


def build_scored_dataset() -> pd.DataFrame:
    df = fetch_census_acs(list(CNY_ZIPS.keys()), ACS_YEAR)

    df["county_name"] = df["zip_code"].map(lambda z: CNY_ZIPS[z][0])
    df["town_label"] = df["zip_code"].map(lambda z: CNY_ZIPS[z][1])
    df["dist_to_clay_miles"] = df["zip_code"].map(
        lambda z: round(haversine_miles(CNY_ZIPS[z][2], CNY_ZIPS[z][3], MICRON_LAT, MICRON_LON), 2)
    )

    df["vacancy_rate_pct"] = (df["vacant_units"] / df["total_housing_units"] * 100).round(2)
    df["owner_occ_pct"] = (
        df["owner_occ_units"] / (df["owner_occ_units"] + df["renter_occ_units"]) * 100
    ).round(2)
    df["gross_rent_yield_pct"] = ((df["median_gross_rent"] * 12) / df["median_home_value"] * 100).round(2)
    df["price_to_income"] = (df["median_home_value"] / df["median_income"]).round(2)

    s_prox = min_max(df["dist_to_clay_miles"], invert=True)
    s_yield = min_max(df["gross_rent_yield_pct"], invert=False)
    s_afford = min_max(df["price_to_income"], invert=True)
    s_tight = min_max(df["vacancy_rate_pct"], invert=True)
    s_inc = min_max(df["median_income"], invert=False)

    df["micron_growth_score"] = (
        0.30 * s_prox + 0.25 * s_yield + 0.20 * s_afford + 0.15 * s_tight + 0.10 * s_inc
    ).round(2)

    cols = [
        "zip_code", "county_name", "town_label", "acs_year",
        "total_pop", "median_income", "median_home_value", "median_gross_rent",
        "total_housing_units", "vacant_units", "owner_occ_units", "renter_occ_units",
        "vacancy_rate_pct", "owner_occ_pct", "gross_rent_yield_pct",
        "price_to_income", "dist_to_clay_miles", "micron_growth_score",
    ]
    return df[cols].sort_values("micron_growth_score", ascending=False).reset_index(drop=True)


def upsert_to_postgres(df: pd.DataFrame, dsn: str) -> None:
    import psycopg2
    from psycopg2.extras import execute_values

    cols = list(df.columns)
    values = [tuple(None if pd.isna(v) else v for v in row) for row in df.itertuples(index=False, name=None)]
    update_clause = ", ".join(f"{c} = EXCLUDED.{c}" for c in cols if c != "zip_code")
    query = f"""
        INSERT INTO cny_zip_metrics ({", ".join(cols)})
        VALUES %s
        ON CONFLICT (zip_code) DO UPDATE SET {update_clause}, updated_at = NOW();
    """
    with psycopg2.connect(dsn) as conn:
        with conn.cursor() as cur:
            execute_values(cur, query, values)
        conn.commit()


if __name__ == "__main__":
    scored = build_scored_dataset()
    scored.to_csv("cny_micron_scores.csv", index=False)
    print(scored[["zip_code", "town_label", "median_home_value", "gross_rent_yield_pct",
                  "dist_to_clay_miles", "micron_growth_score"]].head(15).to_string(index=False))

    db_url = os.getenv("DATABASE_URL")
    if db_url:
        upsert_to_postgres(scored, db_url)
        print("\nSynced to PostgreSQL.")
    else:
        print("\nSaved cny_micron_scores.csv (set DATABASE_URL to upsert into PostgreSQL).")
