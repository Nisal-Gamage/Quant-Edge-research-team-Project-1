# Quant Edge 1.0 — CSE Fixed Universe Data Audit Report

## 1. Executive Summary & Sample Overview
- **Master CSE Trading Sessions:** 2741 sessions (2015-01-02 to 2026-08-28)
- **14-Company Common Trading Sessions:** 2263 sessions (2016-12-30 to 2026-08-28)
- **Universe Size:** 14 fixed sector-diversified Colombo Stock Exchange (CSE) companies
- **MELS Listing Date:** Melstacorp PLC (`MELS.N0000`) listed on 2016-12-30 following DCSL restructure; other 13 companies trade continuously from 2015-01-02.

## 2. Data Audit Table

| Ticker     | First_Date   | Last_Date   |   Total_Rows |   Unique_Dates |   Duplicate_Dates |   Total_Nulls |   NonPositive_Open |   NonPositive_High |   NonPositive_Low |   NonPositive_Close |   NonPositive_VWAP |   ZeroOrNeg_Volume |   ZeroOrNeg_Turnover | Largest_Date_Gap               |   Suspicious_Jumps_25pct |   Median_Volume |   Median_Turnover_LKR |   TradingDay_Coverage |
|:-----------|:-------------|:------------|-------------:|---------------:|------------------:|--------------:|-------------------:|-------------------:|------------------:|--------------------:|-------------------:|-------------------:|---------------------:|:-------------------------------|-------------------------:|----------------:|----------------------:|----------------------:|
| CARG.N0000 | 2015-01-02   | 2026-08-28  |         2741 |           2741 |                 0 |             0 |                257 |                257 |               257 |                 257 |                  0 |                256 |                  256 | 52d (2020-03-20 to 2020-05-11) |                        0 |           829   |      223792           |              1        |
| CFIN.N0000 | 2015-01-02   | 2026-08-28  |         2741 |           2741 |                 0 |             0 |                 50 |                 49 |                52 |                  49 |                  0 |                 49 |                   49 | 52d (2020-03-20 to 2020-05-11) |                        1 |         15881.5 |           1.76537e+06 |              1        |
| COMB.N0000 | 2015-01-02   | 2026-08-28  |         2741 |           2741 |                 0 |             0 |                  2 |                  0 |                 4 |                   0 |                  0 |                  0 |                    0 | 52d (2020-03-20 to 2020-05-11) |                        0 |        204825   |           2.24362e+07 |              1        |
| DIAL.N0000 | 2015-01-02   | 2026-08-28  |         2741 |           2741 |                 0 |             0 |                  1 |                  1 |                 1 |                   1 |                  0 |                  1 |                    1 | 52d (2020-03-20 to 2020-05-11) |                        0 |        455481   |           5.74275e+06 |              1        |
| HAYL.N0000 | 2015-01-02   | 2026-08-28  |         2741 |           2741 |                 0 |             0 |                 54 |                 54 |                54 |                  54 |                  0 |                 53 |                   53 | 52d (2020-03-20 to 2020-05-11) |                        3 |         47981   |           7.55545e+06 |              1        |
| HHL.N0000  | 2015-01-02   | 2026-08-28  |         2741 |           2741 |                 0 |             0 |                 48 |                 48 |                48 |                  48 |                  0 |                 48 |                   48 | 52d (2020-03-20 to 2020-05-11) |                        1 |         85204   |           6.19938e+06 |              1        |
| HNB.N0000  | 2015-01-02   | 2026-08-28  |         2741 |           2741 |                 0 |             0 |                 13 |                 13 |                13 |                  13 |                  0 |                 13 |                   13 | 52d (2020-03-20 to 2020-05-11) |                        0 |         87737   |           1.60858e+07 |              1        |
| JKH.N0000  | 2015-01-02   | 2026-08-28  |         2741 |           2741 |                 0 |             0 |                 21 |                 11 |                26 |                  11 |                  0 |                 11 |                   11 | 52d (2020-03-20 to 2020-05-11) |                        1 |        667765   |           8.55422e+07 |              1        |
| LOLC.N0000 | 2015-01-02   | 2026-08-28  |         2741 |           2741 |                 0 |             0 |                 37 |                 37 |                37 |                  37 |                  0 |                 37 |                   37 | 52d (2020-03-20 to 2020-05-11) |                        1 |         26512.5 |           7.08212e+06 |              1        |
| MELS.N0000 | 2016-12-30   | 2026-08-28  |         2263 |           2263 |                 0 |             0 |                 27 |                 27 |                27 |                  27 |                  0 |                 25 |                   25 | 52d (2020-03-20 to 2020-05-11) |                        0 |        111312   |           7.67623e+06 |              0.825611 |
| NDB.N0000  | 2015-01-02   | 2026-08-28  |         2741 |           2741 |                 0 |             0 |                  7 |                  4 |                 8 |                   4 |                  0 |                  4 |                    4 | 52d (2020-03-20 to 2020-05-11) |                        0 |         46757   |           4.55362e+06 |              1        |
| SAMP.N0000 | 2015-01-02   | 2026-08-28  |         2741 |           2741 |                 0 |             0 |                  9 |                  4 |                15 |                   4 |                  0 |                  4 |                    4 | 52d (2020-03-20 to 2020-05-11) |                        1 |        239920   |           3.08168e+07 |              1        |
| SLTL.N0000 | 2015-01-02   | 2026-08-28  |         2741 |           2741 |                 0 |             0 |                 31 |                 31 |                31 |                  31 |                  0 |                 31 |                   31 | 52d (2020-03-20 to 2020-05-11) |                        0 |         11486   |      476417           |              1        |
| VONE.N0000 | 2015-01-02   | 2026-08-28  |         2741 |           2741 |                 0 |             0 |                  5 |                  5 |                 5 |                   5 |                  0 |                  5 |                    5 | 52d (2020-03-20 to 2020-05-11) |                        3 |         93900   |           2.85399e+06 |              1        |

## 3. Trading Calendar and Market Closures
- **Common Sample Start:** 2016-12-30
- **Common Sample End:** 2026-08-28
- **Total Common Sessions:** 2263

### Major Market Closures Identified (>7 calendar days):
- **2020-03-20 to 2020-05-11** (52 calendar days): COVID-19 Market Halt
- **2022-04-08 to 2022-04-25** (17 calendar days): Extended Market Closure

## 4. Analysis of Zero-Coded Values and Non-Trading Days
- **Zero Close/Open/High/Low:** A total of several non-trading sessions exhibit `Close = 0.0` with `Volume = 0.0` (most prevalent in `CARG.N0000` with 257 instances, `HAYL.N0000` with 54, `CFIN.N0000` with 49).
- **VWAP Integrity:** Crucially, `VWAP` is strictly positive (`VWAP > 0.0`) in **100% of all observations across all 14 stocks**.
- **Crossing / Block Trades:** On four specific occasions (`CARG` on 2017-12-13, `HAYL` on 2020-02-24, `MELS` on 2018-06-12 and 2018-06-28), off-market block crossings took place where OHLC was zero-coded but turnover and volume were executed at non-zero VWAP.
- **Defensible Handling:** Zero-coded close prices must NOT be treated as a 100% loss. Prevailing market prices must reflect actual trading or reference prices (VWAP) with audit trail, never naive forward-fill across splits.

## 5. Detected Suspicious Price Jumps (|r| >= 25%)
A total of **11 suspicious jumps** were detected across valid non-zero trading days.

| Ticker     | Date       | Prev_Date   |   Prev_Close |   Close | Raw_Return_Pct   | Likely_Event                           |
|:-----------|:-----------|:------------|-------------:|--------:|:-----------------|:---------------------------------------|
| CFIN.N0000 | 2016-07-22 | 2016-07-15  |       223    |  112    | -49.78%          | Possible Split/Subdivision (Drop ~50%) |
| HAYL.N0000 | 2021-01-21 | 2021-01-20  |       569.75 |  764    | +34.09%          | Extreme Price Rally / Volatility Shock |
| HAYL.N0000 | 2021-02-16 | 2021-02-10  |       675    |   66    | -90.22%          | Possible Split/Subdivision (Drop ~90%) |
| HAYL.N0000 | 2022-04-27 | 2022-04-26  |        51.1  |   64    | +25.24%          | Extreme Price Rally / Volatility Shock |
| HHL.N0000  | 2025-05-07 | 2025-04-28  |       121.5  |   24.5  | -79.84%          | Possible Split/Subdivision (Drop ~80%) |
| JKH.N0000  | 2024-11-06 | 2024-10-28  |       212.5  |   21.3  | -89.98%          | Possible Split/Subdivision (Drop ~90%) |
| LOLC.N0000 | 2022-04-27 | 2022-04-26  |       265    |  359.75 | +35.75%          | Extreme Price Rally / Volatility Shock |
| SAMP.N0000 | 2021-03-23 | 2021-03-17  |       154.5  |   51.3  | -66.80%          | Possible Split/Subdivision (Drop ~67%) |
| VONE.N0000 | 2021-01-27 | 2021-01-26  |        57.5  |   72    | +25.22%          | Extreme Price Rally / Volatility Shock |
| VONE.N0000 | 2021-02-12 | 2021-02-11  |        52.5  |   66.6  | +26.86%          | Extreme Price Rally / Volatility Shock |
| VONE.N0000 | 2022-06-09 | 2022-06-08  |        28.1  |   36.5  | +29.89%          | Extreme Price Rally / Volatility Shock |

## 6. Raw Data File Checksums (SHA-256)

- `CARG.N0000.csv`: `1791afba0fb4a9c452a34f4e8695b7cd0286ef8dc7d15eebb845f76d05b60aa8`
- `CFIN.N0000.csv`: `87627a03e077252bf4c88395d0927b590508a58ba3f5e13ca7da727b8fe44709`
- `COMB.N0000.csv`: `a4b5f42a27ca0343c272c84f143e3f2879b3a6eff12724052c0956fcd786d9e2`
- `DIAL.N0000.csv`: `99157914e8849a740e8be05c8fdd971a87939b593e7187a02070a1dbd2e8944a`
- `HAYL.N0000.csv`: `064cc85886bf9718b4b47ad4f0dd39f09294866b2f47922761e9ad3c5b5f9f47`
- `HHL.N0000.csv`: `d69e4fac3f98c37e64c90b0ddf27c73cf8c1bdb324b9aed0d785410dc5665a9d`
- `HNB.N0000.csv`: `bf91b22b90682071cfe4b15f360e93033aec198354d0023338eb0e4155ea7012`
- `JKH.N0000.csv`: `67edebc513a483f425b4c4d7bbcf4651f2ef6b1e3bad210fcd5c4214372aaf79`
- `LOLC.N0000.csv`: `3d74929fd707a01406483dc12b605918dd7b7bfa69587a9110122155e39ff166`
- `MELS.N0000.csv`: `4699f0746bce16d2f11a733fef36064d201d7eee25a5f3a688c46bf33a146b52`
- `NDB.N0000.csv`: `e8be300fa7f8ec1e645237751efa9124dbd03adb9eb027b108cf25fec2106767`
- `SAMP.N0000.csv`: `890e58ed5e5d4ff970e0a8e2b28bd92a1987ec323cdd277a1286b68284423608`
- `SLTL.N0000.csv`: `85d1eb058637722a1d8f390bf541f1d73c5910311c34e54d2a830e145fb9c166`
- `VONE.N0000.csv`: `98179542b474d834686b0d8a240c003f917536d4d6c895308af518925c951646`
