# Brief: a 24/7 Windows server for the trading robots

Paste this into a new Claude session (e.g. one with a browser) to research and set up the server
together. It is self-contained.

## Goal

Run my automated trading 24/7 **without my own PC switched on**: a rented Windows server (VPS)
in the cloud that runs MetaTrader 5 with my trading robots, plus my Python research tools.

## Context

- I'm building "QuantLab", a Python project (GitHub repo `Trading-algo`, working branch
  `claude/algo-trading-strategy-software-rmm6zn`). Project memory: `docs/RESEARCH_LOG.md`.
- The strategy: an opening range breakout (60-minute range, US session 9:30 New York) on three
  FTMO CFD markets: GER40.cash, US100.cash, XAUUSD. It is an MQL5 Expert Advisor
  (`mql5/QuantLabORB.mq5`), one copy per chart. It places at most one trade per market per day,
  with stop orders that sit on the broker's server, so millisecond latency does not matter.
- The account is with the prop firm **FTMO** (MT5, server "FTMO-Demo" for trials). The account
  NUMBER will change several times: free trial (14 days) -> maybe another trial -> FTMO challenge
  -> verification -> funded account. So the hosting must make switching accounts easy.
- Python tools also need to run there now and then: `python -m quantlab.fills` (reads MT5 trade
  history via the MetaTrader5 Python package, Windows only), MT5 data downloads
  (`python -m quantlab.mt5 download ...`), and installing/compiling the robot
  (`python -m quantlab.mql5 install`).

## Why not MetaQuotes' built-in MT5 VPS

It's simple (rent inside MT5, migrate charts), but as far as we know it is tied to ONE trading
account, so every new FTMO account means renting and migrating again, and it can't run Python.
To verify: whether a MetaQuotes VPS subscription can be moved to another account.

## Requirements for the server

- **Windows** (Windows Server 2019/2022 or Windows 10/11): MT5 and the MetaTrader5 Python package
  are Windows-only. The price must include the Windows licence (often an extra monthly fee).
- At least 2 CPU cores, 4 GB RAM (8 GB comfortable), 40+ GB disk (years of 5-minute data).
- Location: Europe (Germany / UK), close to me (Slovenia) and to FTMO's servers. Not critical.
- Remote Desktop (RDP) access; stable uptime; monthly or short commitment preferred.
- Budget: roughly EUR 10-30 per month all-in (with Windows licence and VAT).
- Allowed by FTMO (EAs and VPS are allowed in FTMO's rules; verify nothing forbids it).

## What to research

1. Compare 3-5 offers that meet the requirements: total monthly price incl. Windows licence and
   VAT, contract term / setup fee, location, RAM/CPU/disk. Candidates mentioned so far: Contabo
   (Cloud VPS 4: 4 vCPU, 8 GB, 100 GB, Windows licence extra), Hetzner, AWS Lightsail Windows,
   Azure, "forex VPS" providers with MT5 preinstalled.
2. Confirm whether a MetaQuotes MT5 VPS can be transferred to another account (if yes, it might be
   simpler for the robots alone).
3. Pick one and order it. **I enter my own payment and passwords; never type them into the chat.**

## Setup steps once the server exists (to do together)

1. Connect from my PC: Remote Desktop Connection -> server IP -> user Administrator + my password.
   Keep Windows updated; use a strong unique password.
2. Install **MetaTrader 5** (from FTMO's client area or metatrader5.com), log in to the FTMO
   account, enable Tools -> Options -> Expert Advisors -> "Allow algorithmic trading", and set
   Tools -> Options -> Charts -> "Max bars in chart" = Unlimited.
3. Install **Git** and **Python 3.11+** (add to PATH), then:
   ```
   git clone <repo URL> Trading-algo
   cd Trading-algo
   git checkout claude/algo-trading-strategy-software-rmm6zn
   python -m venv .venv
   .venv\Scripts\pip install -r requirements.txt
   .venv\Scripts\pip install MetaTrader5
   .venv\Scripts\python -m quantlab.mql5 install
   ```
   The last command copies the robot into MT5 and compiles it ("Compiled OK").
4. In MT5 open three charts (GER40.cash, US100.cash, XAUUSD, any timeframe, e.g. M5), drag
   **QuantLabORB** onto each, Common tab: "Allow Algo Trading"; Inputs:
   | Chart | Session | Opening range | Take profit | Weight | Multiplier | CushionMultiplier | StartBalance |
   |---|---|---|---|---|---|---|---|
   | GER40.cash | US | 60 | 0 | 0.335 | 2 | 1 | the account's starting balance |
   | US100.cash | US | 60 | 0 | 0.256 | 2 | 1 | same |
   | XAUUSD | US | 60 | 0 | 0.408 | 2 | 1 | same |
   (On a demo/trial the plan size can stay at 2 to rehearse the challenge.) Green "Algo Trading"
   button on; each chart's Experts tab shows "started: demo account ...".
5. Make MT5 survive reboots: Windows auto-logon for the Administrator user (or a scheduled task
   "At log on" that starts terminal64.exe), and a shortcut to MT5 in the Startup folder
   (`shell:startup`). MT5 reopens its charts with the robots attached. Set Windows Update active
   hours / restart outside 15:00-23:00 CET (the robots trade ~15:30-22:00 CET).
6. Turn OFF the robots on my home PC (Algo Trading button) so they don't trade twice.
7. Verify: next US session (~16:30 CET) the robots log the opening range and place orders; later
   `.venv\Scripts\python -m quantlab.fills` on the server shows the trades and real costs.

## Done when

- The robots trade every US session with my PC off.
- Switching to a new FTMO account = log in to it in MT5 on the server and restart the three charts.
- The fill report runs on the server.
