-- Nạp 3 bảng Dimension từ core_coupon_clean bằng SQL chuẩn (tương thích DuckDB & PostgreSQL)

INSERT INTO dim_user_profile (
    profile_id,
    gender,
    age,
    maritalstatus,
    has_children,
    education,
    occupation,
    income,
    bar,
    coffeehouse,
    carryaway,
    restaurantlessthan20,
    restaurant20to50
)
SELECT DISTINCT
    profile_id,
    gender,
    age,
    maritalstatus,
    has_children,
    education,
    occupation,
    income,
    bar,
    coffeehouse,
    carryaway,
    restaurantlessthan20,
    restaurant20to50
FROM core_coupon_clean
ORDER BY profile_id;

INSERT INTO dim_context (
    context_id,
    destination,
    passenger,
    weather,
    temperature,
    time
)
SELECT
    CAST(ROW_NUMBER() OVER (ORDER BY destination, passenger, weather, temperature, time) AS INTEGER) AS context_id,
    destination,
    passenger,
    weather,
    temperature,
    time
FROM (
    SELECT DISTINCT destination, passenger, weather, temperature, time
    FROM core_coupon_clean
) AS ctx;

INSERT INTO dim_coupon (
    coupon_id,
    coupon,
    expiration
)
SELECT
    CAST(ROW_NUMBER() OVER (ORDER BY coupon, expiration) AS INTEGER) AS coupon_id,
    coupon,
    expiration
FROM (
    SELECT DISTINCT coupon, expiration
    FROM core_coupon_clean
) AS cpn;
