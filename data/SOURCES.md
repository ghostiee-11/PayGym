# Data sources

Audit date: 2026-12-24. Every source PayGym calibrates from is listed here with how it is accessed, what it covers, its terms, and what this repository may contain from it. Re-check terms before each calibration snapshot.

## Summary

| Source | Used for | Access | Coverage found | Commit policy |
|---|---|---|---|---|
| NPCI UPI ecosystem statistics | Issuer base rates, user-caused (BD) and issuer-technical (TD) failure rates | Browser download, one file per month | 24 months collected, Dec 2024 to Nov 2026 | Fitted parameters and file hashes only |
| Juspay status page (Instatus) | India gateway incident durations and causes | Public RSS feed | 25 notices, Feb 2024 to May 2026 (9 production) | Derived incident table with attribution |
| Statuspage-hosted PSPs (Worldpay, GoCardless) | Pooled outage duration and severity distribution | Public JSON API | Last 50 incidents per provider | Derived incident table with attribution |
| Razorpay status page (Statping) | Cross-check only | Public JSON API | Current state and rolling 24h / 7d uptime only | Nothing |
| Published incident accounts | Shape and speed of acute collapses | Read and cite | Individual events | Citations only |
| Vendor posts on acquirer×issuer spread | Range for the swept interaction term | Read and cite | Claims without methodology | Citations only |

## NPCI UPI ecosystem statistics

- **Page:** https://www.npci.org.in/product/ecosystem-statistics/upi, tab "Top 50 Member Performance" (Remitter and Beneficiary views). The older URL `/statistics/bd-td-and-uptime` now returns 404.
- **Fields (remitter view):** bank, total volume (Mn), Approved %, BD %, TD %, debit reversal count, debit reversal success %, UDIR auto-update SR %, UDIR refund SR %.
- **Coverage collected (2026-12-24):** 24 monthly remitter files, Dec 2024 to Nov 2026, listed with SHA-256 in `data/npci_manifest.csv`. Older months could not be collected: Sep to Nov 2024 link to the Dec 2024 file and Aug 2024 makes the page return HTTP 500.
- **NPCI publishing errors found:** the Sep 2025 and Aug 2026 files carry the wrong month in their title row (volumes confirm the selected month); the Sep 2026 link is relative and resolves to the wrong path; the Dec 2025 and Nov 2025 selections first returned the same file before a retry.
- **Format drift across months:** percentages as text (`"92.94%"`) or fractions (`0.9201`), numbers with or without thousands separators, header spellings (`Sr_No`, `Sr. No.`, `upi_remitter_banks`, `UPI Remitter Banks`), bank-name capitalisation, and UDIR columns only in some months. The parser matches columns by normalised header name.
- **Definitions (NPCI glossary):** BD covers customer and business reasons (wrong PIN, limits). TD covers "unavailability of systems and network issues on bank or NPCI side". TD is therefore an issuer-side failure that switching gateway cannot avoid (D-13b).
- **Magnitudes seen (Nov 2026, top 20 remitter banks):** BD roughly 5% to 24%, TD roughly 0.00% to 0.6%. Monthly TD averages hide short acute collapses, so collapse shapes come from incident accounts, not from these tables.
- **No PSP-level declines:** the "UPI Applications" and "Top 15 PSPs" tabs carry volumes, not decline rates. There is no public gateway-side TD.
- **Useful extra:** debit reversal and UDIR success rates inform the failed-but-debited retry edge case (#11).
- **Access:** automated requests are refused by the site's CDN (HTTP 403, including `robots.txt`). PayGym does not try to work around this. Files are downloaded in a normal browser session, one page visit per file, saved to `data/raw/npci/npci_upi_remitter_YYYY-MM.xlsx`, and checked against `data/npci_manifest.csv`.
- **Terms:** https://www.npci.org.in/terms-and-condition. No data licence is granted. The terms prohibit caching and framing of site contents and require written permission for links to internal pages.
- **Commit policy:** raw and processed NPCI tables stay local (git-ignored). Only fitted parameters are committed, with NPCI cited in text. A permission request to NPCI for linking and for publishing derived tables is pending.

## Juspay status page

- **Page:** https://status.juspay.in (Instatus). Feeds: `/history.rss`, `/history.atom`; components: `/v2/components.json` (API, Payment Page, SDK, Production Dashboard, Sandbox).
- **Coverage:** 25 notices from 2024-02-02 to 2026-05-27. Each has a duration, timestamps and usually a root cause. 16 are automated sandbox checks; 9 affect production.
- **Use:** India gateway incident durations and causes. The component allow-list (edge case #49) keeps API and Payment Page and drops Sandbox and Dashboard.
- **Commit policy:** a small derived table (dates, duration, component, link) with attribution.

## Statuspage-hosted payment providers

- **Providers with Atlassian Statuspage APIs:** Worldpay (`status.worldpay.com`), GoCardless (`status.gocardless.com`, which redirects to `www.gocardless-status.com`). Mollie and Hyperswitch answer `summary.json` but not `incidents.json`.
- **Cap:** `/api/v2/incidents.json` returns only the 50 most recent incidents. For Worldpay that is about 6 weeks; for GoCardless 25 incidents back to 2026-02. Older incidents need the paginated `/history` pages; check each provider's terms before collecting them.
- **Use:** a pooled outage-duration and severity distribution with a per-provider effect. These are not Indian gateways, so they inform the distribution's shape, not India-specific frequency.

- **Fetched:** 2026-12-24 by `python -m paygym.calibration.status --fetch` into `data/raw/status/` (git-ignored). Derived table: `data/processed/outages.csv`; fit: `calibration/outages-2026-12-24.yaml`. Incidents posted with zero duration (retroactive notices) are dropped from the fit.

## Razorpay status page

- **Page:** https://status.razorpay.com (Statping). Public endpoint: `/api/services`.
- **Public data:** current online state, `online_24_hours`, `online_7_days`, `failures_24_hours`, for Payments API, Checkout, Dashboard, Payment Link, Optimizer, RazorpayX Payouts and Payroll. Monitor data starts 2026-11-17 and comes from 10-second endpoint checks.
- **Not public:** per-service history (`/uptime_data`, `/failures`) and messages return `user not authenticated`. The public incidents list is empty.
- **Use:** cross-check only. It cannot support fitting outage rates.

## Providers with no usable public status API found

Cashfree (custom app with no documented API; to investigate in P1), PayU, PhonePe, Paytm, BillDesk, Easebuzz, CCAvenue (no reachable status endpoint), Stripe and Adyen (custom pages), Checkout.com (HTTP 403).

## Published incident accounts

- Razorpay, IPL 2024 opener: success rate 98.5% to 95% to 92% in about 90 seconds. Analytics India Magazine, "Inside Razorpay's engineering behind billions of transactions".
- UPI outage of April 2025 attributed to a surge in API calls. Outlook Money and Business Standard reports.
- Juspay root causes from its own status notices (for example, a 2-minute KV failover in May 2026 and a stuck database failover in Dec 2025).

## Acquirer×issuer approval spread

No independent or peer-reviewed measurement was found.

- Yuno blog: a better-matched acquirer recovers 10 to 20 percentage points on the same issuer BIN. Vendor claim, no methodology.
- Airwallex blog: a worked illustration with about 12 points of spread in opposite directions for two issuers. Illustrative, not measured.
- Adyen notes that gross and net acceptance definitions differ, so cross-provider comparisons need matching definitions.

PayGym therefore treats the interaction term as an assumption swept from 0 to 20 points (D-13h).

## Open Bandit Dataset

Used in P3 to validate OPE estimators against published results (Saito et al., NeurIPS 2021 Datasets and Benchmarks track, arXiv:2008.07146). Confirm its licence before P3.
