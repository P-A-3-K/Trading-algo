# Event calendars

Dates of scheduled US macro events, used by `python -m quantlab.orb_events` (does ORB behave
differently on these days?).

| File | Event | Source |
|---|---|---|
| `fomc.csv` | FOMC decision days (the day the statement was released, 14:00 New York); unscheduled meetings marked `FOMC_UNSCHEDULED` | Federal Reserve: <https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm> and `fomchistorical2016.htm` ... `fomchistorical2020.htm`, read 2026-12-01 (statement links `monetaryYYYYMMDDa.htm`; 8 meetings per year 2016-2026; 9 Dec 2026 from the published schedule) |
| `cpi.csv` | CPI release days (8:30 New York) | BLS archive <https://www.bls.gov/bls/news-release/cpi.htm>, imported with `python -m quantlab.events import-bls` |
| `nfp.csv` | Employment Situation (jobs report) days (8:30 New York) | BLS archive <https://www.bls.gov/bls/news-release/empsit.htm>, same import |

BLS refuses scripted downloads, so its two archive pages are saved by hand in a browser
(Ctrl+S, "Webpage, HTML only") and imported: each archived release is named by its date
(`cpi_MMDDYYYY.htm`, `empsit_MMDDYYYY.htm`).
