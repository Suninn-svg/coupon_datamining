-- Nạp bảng fact_coupon_offer bằng cách nối core_coupon_clean với các bảng Dimension

INSERT INTO fact_coupon_offer (
    offer_id,
    profile_id,
    context_id,
    coupon_id,
    travel_time_bin,
    tocoupon_geq15min,
    tocoupon_geq25min,
    direction_same,
    accepted
)
SELECT
    c.offer_id,
    c.profile_id,
    dctx.context_id,
    dcpn.coupon_id,
    c.travel_time_bin,
    c.tocoupon_geq15min,
    c.tocoupon_geq25min,
    c.direction_same,
    c.y AS accepted
FROM core_coupon_clean AS c
INNER JOIN dim_context AS dctx
    ON c.destination = dctx.destination
    AND c.passenger = dctx.passenger
    AND c.weather = dctx.weather
    AND c.temperature = dctx.temperature
    AND c.time = dctx.time
INNER JOIN dim_coupon AS dcpn
    ON c.coupon = dcpn.coupon
    AND c.expiration = dcpn.expiration
ORDER BY c.offer_id;
