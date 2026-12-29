CREATE TABLE IF NOT EXISTS cny_zip_metrics (
    zip_code             VARCHAR(5) PRIMARY KEY,
    county_name          VARCHAR(50) NOT NULL,
    town_label           VARCHAR(80),
    acs_year             INT NOT NULL,
    -- Core Census ACS 5-Year Fields
    total_pop            INT,
    median_income        NUMERIC(12, 2),
    median_home_value    NUMERIC(12, 2),
    median_gross_rent    NUMERIC(10, 2),
    total_housing_units  INT,
    vacant_units         INT,
    owner_occ_units      INT,
    renter_occ_units     INT,
    -- Derived Real Estate Metrics
    vacancy_rate_pct     NUMERIC(6, 2),
    owner_occ_pct        NUMERIC(6, 2),
    gross_rent_yield_pct NUMERIC(6, 2),
    price_to_income      NUMERIC(6, 2),
    dist_to_clay_miles   NUMERIC(6, 2),
    -- Composite Scoring
    micron_growth_score  NUMERIC(5, 2),
    updated_at           TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_micron_score
    ON cny_zip_metrics (micron_growth_score DESC);
