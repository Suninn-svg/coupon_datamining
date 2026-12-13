-- Các View phân tích phục vụ Dashboard (chuẩn ANSI SQL, tương thích DuckDB & PostgreSQL)

CREATE VIEW v_offer_wide AS
SELECT
    f.offer_id,
    f.profile_id,
    f.travel_time_bin,
    f.tocoupon_geq15min,
    f.tocoupon_geq25min,
    f.direction_same,
    f.accepted,
    u.gender,
    u.age,
    u.maritalstatus,
    u.has_children,
    u.education,
    u.occupation,
    u.income,
    u.bar,
    u.coffeehouse,
    u.carryaway,
    u.restaurantlessthan20,
    u.restaurant20to50,
    ctx.destination,
    ctx.passenger,
    ctx.weather,
    ctx.temperature,
    ctx.time,
    cpn.coupon,
    cpn.expiration,
    p.model_run_id,
    p.fold,
    p.proba,
    p.pred_at_0_50,
    p.pred_at_opt_threshold,
    cl.cluster_id,
    cl.algorithm AS cluster_algorithm
FROM fact_coupon_offer AS f
INNER JOIN dim_user_profile AS u ON f.profile_id = u.profile_id
INNER JOIN dim_context AS ctx ON f.context_id = ctx.context_id
INNER JOIN dim_coupon AS cpn ON f.coupon_id = cpn.coupon_id
LEFT JOIN fact_prediction AS p ON f.offer_id = p.offer_id
LEFT JOIN dm_cluster AS cl ON f.offer_id = cl.offer_id;

CREATE VIEW v_calibration AS
SELECT
    bin_idx,
    CASE bin_idx
        WHEN 0 THEN '0.0-0.1'
        WHEN 1 THEN '0.1-0.2'
        WHEN 2 THEN '0.2-0.3'
        WHEN 3 THEN '0.3-0.4'
        WHEN 4 THEN '0.4-0.5'
        WHEN 5 THEN '0.5-0.6'
        WHEN 6 THEN '0.6-0.7'
        WHEN 7 THEN '0.7-0.8'
        WHEN 8 THEN '0.8-0.9'
        ELSE '0.9-1.0'
    END AS proba_bin,
    COUNT(*) AS n_offers,
    AVG(proba) AS avg_predicted_proba,
    AVG(CAST(accepted AS DOUBLE PRECISION)) AS actual_accept_rate,
    AVG(proba) - AVG(CAST(accepted AS DOUBLE PRECISION)) AS calibration_gap
FROM (
    SELECT
        f.accepted,
        p.proba,
        CASE
            WHEN p.proba >= 0.9 THEN 9
            WHEN p.proba < 0.0 THEN 0
            ELSE CAST(FLOOR(p.proba * 10.0) AS INTEGER)
        END AS bin_idx
    FROM fact_coupon_offer AS f
    INNER JOIN fact_prediction AS p ON f.offer_id = p.offer_id
) AS binned
GROUP BY bin_idx
ORDER BY bin_idx;
