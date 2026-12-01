"""Macro event calendars (FOMC, CPI, jobs report) from the repo's events/ folder.

    python -m quantlab.events                                   # what's loaded, per event and year
    python -m quantlab.events import-bls cpi.htm empsit.htm      # import BLS archive pages saved by hand

FOMC dates come from the Federal Reserve (events/fomc.csv, see events/README.md). BLS refuses
scripted downloads, so its archive pages are saved in a browser and imported here:
  https://www.bls.gov/bls/news-release/cpi.htm     -> events/cpi.csv  (CPI, 8:30 New York)
  https://www.bls.gov/bls/news-release/empsit.htm  -> events/nfp.csv  (jobs report, 8:30 New York)
Each archived release is named by its release date (cpi_MMDDYYYY.htm / empsit_MMDDYYYY.htm).
"""
import re
import sys
from pathlib import Path

import pandas as pd

EVENTS_DIR = Path(__file__).resolve().parents[1] / "events"
BLS = {"cpi": ("CPI", "cpi.csv"), "empsit": ("NFP", "nfp.csv")}


def load(events_dir: Path = None) -> pd.DataFrame:
    """All events: columns date (Timestamp, day), event (FOMC, FOMC_UNSCHEDULED, CPI, NFP)."""
    d = Path(events_dir or EVENTS_DIR)
    parts = []
    for f in sorted(d.glob("*.csv")):
        t = pd.read_csv(f, dtype=str)
        if {"date", "event"} <= set(t.columns):
            parts.append(t[["date", "event"]])
    if not parts:
        return pd.DataFrame(columns=["date", "event"])
    ev = pd.concat(parts, ignore_index=True)
    ev["date"] = pd.to_datetime(ev["date"])
    return ev.drop_duplicates().sort_values("date").reset_index(drop=True)


def parse_bls(html: str) -> dict:
    """{'CPI': [dates], 'NFP': [dates]} from a saved BLS archive page (release file names carry the date)."""
    out = {}
    for kind, mmddyyyy in re.findall(r"archives/(cpi|empsit)_(\d{8})\.htm", html):
        name = BLS[kind][0]
        date = pd.Timestamp(f"{mmddyyyy[4:]}-{mmddyyyy[:2]}-{mmddyyyy[2:4]}")
        out.setdefault(name, set()).add(date)
    return {k: sorted(v) for k, v in out.items()}


def import_bls(files, events_dir: Path = None) -> dict:
    """Read saved BLS archive pages and (re)write events/cpi.csv and events/nfp.csv. Returns counts."""
    d = Path(events_dir or EVENTS_DIR)
    found = {}
    for f in files:
        html = Path(f).read_text(encoding="utf-8", errors="replace")
        for name, dates in parse_bls(html).items():
            found.setdefault(name, set()).update(dates)
    counts = {}
    for kind, (name, fname) in BLS.items():
        if name in found:
            dates = sorted(found[name])
            pd.DataFrame({"date": [x.strftime("%Y-%m-%d") for x in dates], "event": name}).to_csv(
                d / fname, index=False)
            counts[name] = len(dates)
    return counts


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "import-bls":
        if len(args) < 2:
            print(__doc__)
            return
        missing = [f for f in args[1:] if not Path(f).exists()]
        if missing:
            print("  File(s) not found: " + ", ".join(missing))
            print("  Browsers usually save to your Downloads folder under the page's title. List them with:")
            print("    Get-ChildItem $HOME\\Downloads -Filter *.htm* | Sort-Object LastWriteTime -Descending")
            print('  and pass the full paths in quotes, e.g. "$HOME\\Downloads\\Consumer Price Index.htm"')
            return
        counts = import_bls(args[1:])
        if not counts:
            print("  No BLS release dates found in those files. Save the archive pages (see the help).")
        for k, n in counts.items():
            print(f"  {k}: {n} release dates -> {EVENTS_DIR / BLS['cpi' if k == 'CPI' else 'empsit'][1]}")
        return
    if args and args[0] in ("-h", "--help"):
        print(__doc__)
        return
    ev = load()
    if ev.empty:
        print("  No event files in", EVENTS_DIR)
        return
    print(ev.assign(year=ev.date.dt.year).pivot_table(index="year", columns="event", values="date",
                                                       aggfunc="count", fill_value=0).to_string())


if __name__ == "__main__":
    main()
