# label_quality ramp-fix diff

## Summary diff (old -> new)

- R1_drivable_top_area_high: `49` -> `21` (delta `-28`)
- ramp_exempted_count (new): `28`
- high_risk_count: `50` -> `50`
- clean_count: `602` -> `602`

## Quick spot-check assets

- high top10 overlays: `reports/label_quality_rampfix/suspects/high_top10`
- ramp_exempted overlays: `reports/label_quality_rampfix/suspects/ramp_exempted` (count=10)

## High-risk trigger concentration (new)

- trigger_counts_in_high: `{'R1_drivable_top_area_high': 21}`

## Note

- With ramp-exemption, top-half drivable cases that are connected from bottom to top-half are marked `R1_ramp_exempted` and excluded from high-risk ranking.
- High overlays should now be more concentrated on non-ramp top-half drivable leak cases (ceiling/wall-like false positives).