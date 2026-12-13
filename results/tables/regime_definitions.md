# Market Volatility Regime Definitions and Sample Partitions

| Rule_Name                      | Threshold_Formula                                                 | Lagged_Input                                          | Lookahead_Leakage                     |   OOS_Calm_Days |   OOS_Crisis_Days |   OOS_Calm_Pct |   OOS_Crisis_Pct |
|:-------------------------------|:------------------------------------------------------------------|:------------------------------------------------------|:--------------------------------------|----------------:|------------------:|---------------:|-----------------:|
| Primary: Expanding Median      | Median(sigma_{m, tau}) for tau in [21, t-1]                       | sigma_{m, t-1} (21-day rolling annualized market vol) | Strictly ZERO (t-1 bound)             |             420 |               842 |          33.28 |            66.72 |
| Robustness: In-Sample 70th Pct | 70th Percentile of sigma_{m, tau} in In-Sample Window (t <= 1000) | sigma_{m, t-1} (21-day rolling annualized market vol) | Strictly ZERO (in-sample fixed bound) |             482 |               780 |          38.19 |            61.81 |
