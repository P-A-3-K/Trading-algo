# Research log

The project's memory: what we built, what we tested (with numbers), what failed and why, and
what's next. Newest status first, then the history. Sharpe = yearly, after costs unless noted.
"A" = the long run, "B" = 2025 to today.

---

## Current status (2026-11-27)

**Goal:** pass an FTMO 2-Step Swing challenge (100K, EUR) with an automated strategy that has a
real edge in BOTH the long run and 2025-2026.

**Where we are:** no strategy is ready for a paid challenge yet. The only surviving candidate is
**ORB (opening range breakout, now a 60-minute range, target 1R since 2026-12-02, US session 9:30 New York) on a
portfolio of GER40.cash + US100.cash + XAUUSD**, whose edge per trade is only 2-4x FTMO's
cost per trade. The unknown that decides it is **real slippage** of stop orders.

**Next step (updated 2026-11-30):** demo robots on the 60-minute ORB plan (2x challenge sizing);
measure real costs with the fill report; buy the FTMO 2-Step 100K only if costs hold.
**Server (2026-11-30):** chose a general Windows VPS over MetaQuotes' MT5 VPS (that one is tied to
one account; FTMO account numbers will change several times; and it can't run Python). Ordered
Contabo Cloud VPS 4 (4 vCPU, 8 GB, 100 GB, Windows) - setup steps in docs/SERVER_SETUP_BRIEF.md.
**Server running (2026-11-30):** Windows Server 2022, updated, time zone Ljubljana, active hours
06:00-23:59; FTMO MT5 logged in to the trial (FTMO-Demo; the generic MT5 defaulted to
MetaQuotes-Demo: "Invalid account" -> search "FTMO" in File > Open an Account first); repo +
.venv + `quantlab.mql5 install` (Compiled OK); 3 charts with QuantLabORB (opening range 60, take
profit 0, weights 0.335/0.256/0.408, Multiplier 2, Cushion 1, start balance 80000); MT5 in the
Startup folder + Sysinternals Autologon; restart test passed (MT5 and robots came back). Home PC:
Algo Trading OFF. Lessons: RDP user must be `.\Administrator` (not `<PC name>\Administrator`);
after a big update restart RDP gives 0x204 for 10-20 min; close RDP with X, never "Sign out".
First trading day on the server: 2026-12-01.
**Earlier next step (kept for history):**
1. ~~Build a fill report~~ done: `python -m quantlab.fills` (asked vs got price for every robot
   fill, slippage in bp, cost per round trip vs the backtest's assumption).
2. Run `QuantLabORB` on an FTMO demo on GER40.cash, US100.cash, XAUUSD, all `Session = US`,
   hosted on MetaQuotes VPS (~$15/month; the user can't keep their PC on).
   2026-11-27: started on the user's PC first (3 charts, Session US, weight 0.33, plan size 1,
   start balance 80000) to check everything runs; VPS after that.
3. After ~2 months (~120 trades): if real costs are at or below the "2% slippage" level, rerun
   the prop check / challenge plan on the 3-market portfolio and decide on the challenge.

**Side projects while the demo runs (2026-12-03):** 1) robot dashboard, 2) trade journal / day
replay, 3) learning module, in that order. 1) done: page /robots (`quantlab/robots.py`): equity vs
FTMO max loss (10% of start) and daily loss (5% of start below the balance at midnight Prague), the
robot's guards and cushion, balance curve, real cost per round trip vs the 2 / 2.5 bp rule, open
positions, profit per day, closed trades, shadow filter verdicts vs real trades. Starting balance =
the first deposit unless typed in. MT5 deal times are the broker clock (NY + 7 h): converted.
First real view (2026-12-03, home PC, investor login): 4 closed trades, ALL closed by the robot
mid-session (Dec 1 three at 12:52 NY at once, Dec 2 GER40 at 11:51 NY), none by stop / target / the
15:58 flatten. **EA bug found:** after a restart or an input change, NewDay() ran with g_day = 0 and
closed today's open trades as "leftovers" BEFORE loading today's saved state. Fixed: leftovers are
closed only when no state for today is saved. Install on the server when the robots are flat.
Entry slippage so far -0.31..+0.14 bp (fine; 4 trades = no conclusion). End-of-day market closes
have no asked price in MT5 history: their exit slippage is unmeasurable and now counts as 0 in the
cost (stops and targets are measured).
2) done (2026-12-03): **Journal & day replay**, page /journal (`quantlab/journal.py`). One market + one New
York day: 5m candles replayed candle by candle (play / step / slider, keys), the 60m opening range forming,
the BACKTEST's trade with the robots' exact settings (ORB 60m, 1R, other-side stop, skip FOMC) and the
ROBOT's real fills (asked vs got). Verdict per day: same trade (entry and exit within 5 bp) / differs /
opposite / robot only / backtest only, with the entry and exit difference in bp. "What happened" timeline
(hidden until the replay reaches it), news of the day (FOMC/CPI/NFP), and a note + tags per market-day in
data/journal/notes.json. Robot trades are cached in data/journal/trades.csv so it works with MT5 closed.
Also works for any ticker with 5m candles (QQQ, EWG, GLD) as practice. Use: check each robot day against
the backtest (would have caught the restart bug: "exit by robot vs backtest target").
3) done (2026-12-03): **Learning module**, page /learn: 6 short lessons + glossary, each with a simulation
to play with and a 2-question check (progress kept in the browser): edge vs luck (best of N coin-flip
strategies, then its next 2 years), costs eat edges (real edge/cost per FTMO market), the ORB step by step
(made-up days), risk per trade and losing streaks (1,000 simulated years), the FTMO challenge as odds
(phase 1 pass/fail by day), look-ahead (honest vs peeking). Numbers quoted are the log's own.
**Infrastructure that is ready:** MT5 data + costs, edge finders, prop simulation, live Python
trader, MQL5 EA (compiled OK on the user's PC, verified in Strategy Tester, matches QuantLab).

**New research direction (2026-11-27): swing structure + AI.** The user's idea: find ranges
the way a trader's eye does, and learn when a pullback continues. Plan:
1. ~~Swing structure on the chart~~ done: strategy "Swing structure (levels)"
   (`strategies/swing_structure.py`). Level 1 = every 3-candle swing; level k+1 = the same rule
   applied to level-k swings; a swing is "taken" when a later candle trades beyond it; each
   swing also records when it became KNOWN in real time (level 1: next candle; level k: when the
   next level-(k-1) swing on its right is confirmed). `swing_table()` gives all of it as a table.
2. Next: event table. Up range = last active prominent swing low -> highest high since; event =
   first return to 50% while the low is unbroken; outcome = high first or low first (1:1 bet,
   50% baseline, target = half the impulse so costs are tiny relative to it). Record features
   (level, impulse size vs ATR, speeds, volume, higher-timeframe trend, time of day).
   2026-11-29: the user showed by hand-drawing how they read legs; written down as
   **Candle legs** (`strategies/candle_legs.py`): green run = up leg, red run = down leg (one
   candle counts; dojis continue the run); up leg's turning point = highest high of the run, but
   if that's on the run's last candle and the first red candle after has a higher high, that red
   high; mirror for down legs. Also the candle BEFORE the run (e.g. SPY 1d 11 Sep 2026: a
   gap-up red candle higher than the one-candle green run after it holds the top), unless that
   candle already holds the previous turning point. Higher-timeframe legs can be overlaid
   ("Also show legs of" 15m..1d, purple/teal, thicker), each point on the exact lower candle
   that made that high/low. Reproduced the user's QQQ 4h path (6-27 Nov 2026) point for point
   except where data feeds differ (a doji in the user's data). A leg is known when the first
   candle of the other colour closes. Plan: these legs are the finest structure; swings of legs
   give bigger levels; then the 50% event table on them.
   2026-11-29: **event table built**: `python -m quantlab.leg_events [tickers] --leg 1h --context 1d
   --days 5`. Leg known when the other colour's first candle closes; event = first return to
   50% before the leg extends; outcome on 5m candles = end first / start first / unclear (same
   candle) / timeout; context = colour of the last closed context candle (with/against).
   Summary per period A/B and group, avg R of a with-the-leg 1:1 trade after costs.
   **Result (1h legs, daily context, 11 ETFs, ~41k events):** a coin flip. End first 49.6% (A) /
   49.3% (B); with the daily candle colour 49.3 / 48.9, against 50.1 / 49.8; up legs 51.8 / 50.1
   vs down 47.4 / 48.5 (= the market's upward drift). avg R slightly negative everywhere.
   Next: breakdowns (leg size, pullback speed, leg length, time of day) and a better context
   (the daily candle legs themselves: direction of the daily leg in progress + where price sits
   in the last confirmed daily leg), verified causal by a cut-off test.
   **Breakdown result (1h legs):** nothing reaches 53%/47% in both periods. Only consistent slice:
   events in the first trading hour 47.4% (A, +/-2.0) / 46.5% (B, +/-4.2): early pullbacks tend
   to continue (a fade worth ~+0.02 R after costs; ~300 events/yr): a thin lead, not a strategy.
   Lesson: "daily leg in progress" = colour of the last closed daily candle by construction (a
   daily leg is confirmed exactly when the colour changes), so it added nothing new. Daily
   position: no effect. **Verdict: 50%-retracement of candle legs = coin flip. Rejected.**
   2026-11-29: user's **narrative** (grind -> sweep of the HTF high -> fast LTF flip) built as a
   rule test: `python -m quantlab.narrative [--ltf 15m --htf 4h]`. Entry = LTF close beyond the
   last LTF structure level (change of character); sweep = HTF leg in progress heading into the
   previous HTF extreme and the last LTF extreme pierced it first; grind = >=3 LTF legs from the
   HTF turn with efficiency < 0.5; fast = flip >= 2x the approach's speed. Trade 1:1 (stop at the
   sweep extreme). Every break recorded for comparison groups. Verified: no look-ahead (cut-off
   test), outcomes recomputed.
   **Result (15m in 4h, 11 ETFs):** full narrative 49.5% +/-3.2 (A, 938) / 50.0% +/-6.0 (B, 270):
   coin flip, **rejected**. Surprise in the baseline: EVERY 15m break of structure wins only
   46.6% +/-0.3 (A, 139k) / 47.0% +/-0.5 (B, 39k) at 1:1: small breaks tend to REVERSE, so the
   fade wins ~53% (~+0.08 R gross, ~+0.04 R after 1 bp, typical stop 25 bp). A sweep removes the
   reversal tendency (~49.5%) without adding an edge. Checked: **regular hours 49.3% (A) / 49.4%
   (B)**, fade R negative even at 0.5 bp; the reversal exists only OUTSIDE regular hours (43.4 /
   44.6%): thin pre/after-market prints, not tradeable. **Rejected.** Lesson: distrust effects that
   live only in extended hours.
   **Structure research summary:** legs, 50% retracements, daily context, the sweep narrative and
   breaks of structure show no edge in regular hours. The AI route on these inputs is judged low
   value for now (flat ingredients). Back to ORB, the only measured edge.
   2026-11-29: **ORB in-play test** built: `python -m quantlab.orb_inplay [--cost 1]`. Each ORB trade
   (30-minute range, rr 0) gets its day's relative volume (9:30-10:00 vs the previous 14 days) and
   relative range (opening range / average daily range of the previous 14 days); thirds set from
   2017-24; edge per trade in bp before/after costs, A vs B.
   **Result (30m range, 11 ETFs, ~26k trades):** all trades +2.22 bp (A) / +1.60 bp (B) gross.
   In-play does NOT help: high relative volume third 2.17 / -0.32; high relative range 1.28 /
   1.77; both high 1.45 / 1.59. (Zarattini's effect is cross-sectional for single stocks; on
   index/gold/FX ETFs busy opens = news whipsaws.) "Neither high" (quiet days) +2.61 / +2.81 bp,
   but that was noticed AFTER the fact: hypothesis only. Robustness check (--range 15 / 60): quiet
   days 2.14/2.41 (15m), 0.75 in B for 60m where IN-PLAY is best (3.75/9.11): flips with the range
   length -> **both filters rejected**. Consistent instead: **longer opening range = bigger edge**
   per trade: 15m 1.98/0.97, 30m 2.22/1.60, **60m 2.62/2.71 bp** (A/B, all trades, +/-0.9/2.1).
   **60-minute range confirmed (2026-11-29):** FTMO check edge/cost (2% slippage): GER40 4.7x,
   US100 2.8x, gold 1.9x, US500 1.7x (rest < 1.1x). On FTMO's own 2026 candles after real costs
   (2% slip) Sharpe US100 0.71 (30m: -0.13), GER40 0.33, gold 0.46: all three positive now.
   11-ETF portfolio Sharpe low costs 1.02 / 0.76 (30m: 1.00 / 0.63), full 0.41 / 0.12. Per market,
   full costs A/B: EWG 0.77/1.00, QQQ 0.35/0.08, GLD 0.27/0.53: all positive in both periods.
   **New main candidate: ORB 60m on GER40 + US100 + gold (Session US).** Next: set the demo
   robots' Opening range to 60; measure the 3-market portfolio
   (`intraday_edges EWG QQQ GLD --only "ORB 60m"`); then prop check + challenge plan.
   **3-market portfolio (EWG+QQQ+GLD, ORB 60m, equal risk, 10% vol in A):** Sharpe full costs
   0.69 (A) / **0.85 (B)**, low costs 1.21 / 1.37, no costs 1.63 / 1.80; return/yr 6.6% / 8.9%;
   worst DD -14.3% / -10.1%; 3/3 markets positive in B. Best and steadiest result so far
   (stronger in 2025+ than before). Next: prop check + challenge plan on it (Portfolio page).
   **Portfolio page, 2016-2026, FTMO-like costs (custom: spread 0.4 bp, slippage 5% of a 5m range,
   no commission/impact), equal risk (EWG 33.5%, QQQ 25.6%, GLD 40.8%):** return 3.8%/yr, Sharpe
   0.78, worst DD -6.8% (legs: EWG 0.85, QQQ 0.30, GLD 0.41; corr EWG-QQQ 0.39, gold ~0).
   (With the app's default "Realistic" costs, 1 bp spread, Sharpe was 0.16: ORB lives or dies by
   costs; at a retail ETF broker it doesn't work.) Prop check FTMO 2-Step: 1x pass 38% / fail 2%
   (24.5 mo); 1.5x 60/10 (17.9 mo); **2x 67/21 (13.4 mo), funded survives 1 yr 91%**; 3x 61/38.
   Challenge plans (36 months, fee EUR 540): 2x->1x funded 30% in 12 mo / 66% in 24, net avg
   EUR 4,787 (bad 10% -1,080, good 10% 11,477); 2x with cushion 27/56%, EUR 4,133; 3x->1x 56/86%,
   EUR 6,586 (most sensitive to a weaker edge).
   **Decision (2026-11-30): plan = 2x challenge -> 1x funded (cushion optional), NOT bought yet.**
   Demo robots set to the plan (Opening range 60, take profit 0, weights GER40 0.335 / US100 0.256
   / gold 0.408, Multiplier 2, CushionMultiplier 1). Buy only after the fill report shows real
   cost per round trip <= ~1.5-2 bp (the run above assumed ~0.8 bp spread + 5% slippage).
3. Base rates 2017-24 vs 2025+ before any AI; then logistic regression / gradient boosting
   trained on 2017-24, judged on 2025+.

**AI plan (2026-11-30):** layered "readings" of the chart -> calibrated up/down model; see
docs/AI_PLAN.md. Layer 2 (market regime: trend / range) built: first try (efficiency over the
last legs) missed clear trends because daily candle legs are tiny and pull back a lot; reading
STRUCTURE on major swings (pullbacks < 1.5 ATR merged, Dow: HH+HL = up, LH+LL = down, else range,
a close beyond the last major low/high ends a trend) matches the eye (GLD 2025-26). Causal (cut-off
test). Awaiting the user's by-eye check.
Layer 3 (volume profile) built 2026-11-30: per-session profiles from 5m candles (volume spread
evenly over each candle's range, regular hours), POC + 70% value area, yesterday's and a 5-session
composite's levels per candle, position vs value, thin/thick density, developing POC; drawn as
per-day histograms + yesterday's POC/VAH/VAL lines. No order book available (Alpaca: bars, trades,
top-of-book quotes; FTMO CFDs: tick volume only).
Layer 4 (fair value gaps as a reading) built 2026-11-30: gaps >= 0.25 ATR from formation to fill,
nearest open bullish/bearish gap readings, fill %, inside/nearby/new; green/red boxes, optional
higher-timeframe gaps. QQQ 5m (3 months): ~1,640 gaps, 98% eventually filled.
AI dataset builder + single-reading scan built 2026-11-30 (`quantlab.ai_dataset build|scan`);
**Scan result (2026-12-01, 11 ETFs, 679k moments; up 35% / down 35% / timeout 30%):** baseline
up-first 50.3% (A) / 48.8% (B). Strongest consistent readings (lowest vs highest fifth, A | B):
position vs yesterday's value area +1.9 | +4.6 (+/-0.5 | 1.0); distance to yesterday's POC +1.8 |
+4.0; daily structure +1.5 | +1.5; distance to today's developing POC +2.2 | +1.2; 5m bullish gap
fill -1.9 | -1.3. Move since open +4.0 | +0.8 and last hour +2.6 | +0.4 faded in 2025+. Regime,
legs, FVG mostly flat. Reading: one factor dominates - momentum relative to where volume traded
(above yesterday's value -> up more often), stronger in 2025+. Small (~51-52% at extremes, ~+0.03 R
alone). Same-day moments overlap, so true +/- ~2x wider. Next: model (logistic + gradient
boosting, train A, judge B, calibration, trading test with costs).
**Model result (2026-12-01, 616k moments, 54 readings): NO edge.** B (unseen): logistic accuracy
50.1% / boosting 50.0% vs naive 51.2%; log loss 0.694 / 0.6956 vs naive 0.6933 (worse than guessing);
calibration meaningless (said 57% -> 46.5%); trading test negative at every threshold (-0.05 to
-0.11 R after 1.5 bp). Boosting on its training years looked great (60% threshold: 63% wins,
+0.22 R, Sharpe 5.3) and collapsed on B: textbook overfitting. **Verdict: layers 1-4 readings do
not predict up/down-first over 1/4 of a daily range on liquid ETFs (consistent with every
structure test). Rejected.** Possible last AI experiment: meta-labelling ORB (predict which ORB
trades work from the readings at entry) - modest expectations.
ORB meta-labelling test built 2026-12-01: `python -m quantlab.orb_meta [--cost 1 --range 60]`. ORB
60m trades on 11 ETFs + the AI dataset's 10:30 readings (known before the orders), directional
readings x side ("with the breakout"), ORB facts (range width/volume vs normal); logistic +
boosting trained on 2017-24 trades, keep best 80/60/40% (cut-offs from A), edge per trade A vs B,
all markets and EWG+QQQ+GLD.
**Result (2026-12-01):** first out-of-sample skill from the AI layers. All 11 markets, B (2025+,
~4.9k trades): AUC 0.540 (both models); edge per trade rises monotonically with selectivity in A
AND B: logistic 2.69 -> 3.07 (best 80%) -> 3.59 (60%) -> 4.15 bp (40%); boosting 2.69 -> 3.70 ->
4.26 -> 5.40 bp; boosting best 80% net bp/yr 4,345 -> 5,663. Our 3 markets (B ~600 trades) noisy:
boosting 80% 4.25 -> 5.72 bp; logistic 40% collapses (1.43). Top readings: side (+, long bias =
drift), vp_density (-, breakouts from thin areas better), orb_rel_range (+, wide ranges), orb
volume (+), daily structure with the breakout (+), 15m/1h trend with the breakout (-).
Caveats: part is long bias; key readings need real volume (CFDs have tick volume only ->
live use would need ETF data on the server sending take/skip to the EA). Next: robustness runs
--no-side and --no-volume; challenge starts with plain ORB once costs are confirmed.
**Robustness (2026-12-01), all 11 markets, B, boosting, edge per trade all -> 80% -> 60% -> 40%:**
full 2.69 -> 3.70 -> 4.26 -> 5.40 (AUC .540); no side 2.69 -> 3.43 -> 4.43 -> 5.73 (.537); no volume
2.69 -> 3.56 -> 4.13 -> 5.63 (.540); **no side + no volume 2.69 -> 3.71 -> 3.84 -> 4.83 (.533),
net bp/yr 4,345 -> 5,621 at 80%**. Logistic loses most of its gain without side (skill is in
combinations). Our 3 markets, strict boosting: 4.25 -> 5.08 -> 5.40 -> 5.91 bp (noisy, ~600 trades).
Remaining readings are price-only (range width vs normal, daily/hourly structure with the breakout,
short-term trend against it, nearby gaps, overnight gap).
**Choice FIXED (to stop looking at B again): boosting, no side, no volume, keep best 80%.**
B has been looked at many times now -> the real test is forward: SHADOW MODE (server computes the
10:30 take/skip verdict from ETF data each day and only logs it; compare kept vs skipped trades on
real FTMO fills after 1-2 months). Challenge still starts with plain ORB once costs are confirmed.
Shadow mode built 2026-12-01 (`quantlab/orb_shadow.py`): `train` (boosting, strict variant, all ETF
history, best-80% cut-off -> data/ai/orb_filter.pkl), `today` (after 10:50 NY: verdict per market
and side from QQQ/EWG/GLD, appended once per day to data/live/orb_shadow.csv; scheduled on the
server via orb_shadow_today.bat at 16:55 CET), `report` (verdicts vs the robots' real MT5 trades:
take vs skip). Robots unchanged. Set up on the server 2026-12-01 (trained, daily task created);
first report after ~60 robot trades.
**ORB exit test (2026-12-02, built; results pending):** ORB got `breakeven_r`, `trail_r` (both in
multiples of the first risk; stop moves only after a finished bar) and `exit_time` (no new entries
after it). intraday_edges variants on top of the robot's rules (60m, skip FOMC), textbook settings
FIXED before seeing results: target 1R, target 2R, break-even at 1R, trailing stop 1R, stop at
middle, out at 12:00, out at 14:00. Run: `python -m quantlab.intraday_edges --only "skip FOMC,exit"`.
Adopt an exit only if it beats the baseline in BOTH A and B on the 3-market portfolio.
Results (11 ETFs, full costs, portfolio Sharpe A | B; baseline 0.52 | 0.33, DD -18.1 | -13.7%):
target 1R 0.58 | 0.49 (DD -17.5 | -9.2%), target 2R 0.62 | 0.37, break-even 1R 0.49 | 0.30,
trailing 1R 0.47 | 0.08, stop at middle 0.05 | -0.09, out at 14:00 0.12 | -0.23, out at 12:00
-0.24 | -0.90. Time exits are the worst: the edge is in holding to the close (late-day trend).
Trailing / middle stop: stopped out by noise. Targets help: per market (A | B) EWG 0.88|1.00 ->
1.07|1.18 (1R), GLD 0.18|0.50 -> 0.26|0.67 (1R), QQQ 0.48|0.18 -> 0.35|0.13 (1R) / 0.54|0.16 (2R).
Caveat: best of 7 tried, modest gain. Next: 3-market portfolio run (EWG QQQ GLD) for target 1R/2R.
3-market portfolio (EWG+QQQ+GLD, full costs, A | B): baseline Sharpe 0.76 | 0.89, ret 7.4 | 9.4%,
DD -13.9 | -9.4%; target 1R 0.86 | 1.05, 8.4 | 11.4%, DD -16.7 | -8.4%; target 2R 0.87 | 0.85,
8.6 | 8.9%, DD -13.3 | -8.6%. Target 1R: better Sharpe and return in both periods, but the worst
DD in A is 2.8 points deeper -> decide with the prop check (pass rate, Portfolio page, RR 1 vs 0 on
all 3 legs). The EA already has the setting (RR input): no code change needed if adopted.
Prop check (Portfolio page, ETF stand-ins EWG/QQQ/GLD 33.5/25.6/40.8, 2016-01 -> 2026-12, 60m,
skip FOMC, custom costs 0.4 / 0.05): RR 0 -> RR 1: Sharpe 0.78 -> 0.94, ret 3.7 -> 3.8%/yr, vol 4.7
-> 4.0%, DD -6.5 -> -6.8%; 2x pass 68 -> 73%, FAIL 19 -> 11%, median 14.0 -> 15.5 months; 3x fail
37 -> 27%; plan 2x (cushion 1x at -4%) then 1x: funded in 24 mo 56 -> 59%, net 3 yr EUR 3,953 ->
4,061. Same return, smoother -> far fewer failed challenges. (MT5 data covers 2026 only: too short.)
**DECISION 2026-12-02: adopt take profit 1R (RR = 1) on all three robots** (EA default now 1.0; the
server charts are changed by hand in their Inputs). Best of 7 tried: expect a smaller real gain.
**ORB entry test (2026-12-02, built; results pending):** ORB got `entry` (touch / candle close),
`direction` (both / with the gap vs yesterday's close / with the trend = 10:30 price vs 50-day
average close), `narrow_only` (range < median of last 20 days), `reverse` (second chance: after a
stop, the opposite break once, stop at the far edge), `entry_until` (no new trades after). Defaults
reproduce the old trades exactly (checked). Variants on top of the robot (60m, skip FOMC, 1R),
textbook settings FIXED before results: candle close, with the gap, with the trend, narrow ranges,
second chance, none after 12:00. Run: `python -m quantlab.intraday_edges --only "robot,entry"`
(then `EWG QQQ GLD` for our portfolio). Adopt only if better in BOTH A and B on our 3 markets.
Results, Sharpe A | B, full costs. 11 ETFs: robot 1R 0.58 | 0.49; candle close -0.52 | -0.32;
with gap 0.47 | 0.28; with trend 0.44 | 0.56; narrow -> 0.41 | -0.81; second chance 0.44 | 0.09;
none after 12:00 0.56 | 0.41. Our 3 (EWG+QQQ+GLD): robot 0.86 | 1.05 (ret 8.4 | 11.4%, DD -16.7 |
-8.4%); candle close -0.01 | 0.08; with gap 1.02 | 1.16 (10.2 | 14.2%, DD -13.4 | -8.4%); with
trend 1.09 | 0.99; narrow 0.34 | -0.22; second chance 0.95 | 0.77; none after 12:00 0.79 | 0.83.
Candle close loses even before costs (1.06 vs 1.96): the edge is in the first moments of the break.
"With the gap" passes the 3-market rule but FAILS the 11-market check (0.58|0.49 -> 0.47|0.28), and
inside our 3 it is uneven (EWG 1.07|1.18 -> 0.94|0.50, QQQ 0.35|0.13 -> 0.55|0.87, GLD 0.26|0.67 ->
0.49|0.91) with half the trades; after 13 ideas tried, likely luck -> NOT adopted (noted as a
candidate). Robot unchanged: 60m, skip FOMC, target 1R. ORB tweaks now have diminishing returns.
**Second strategy screen (2026-12-02, `python -m quantlab.second_edges`):** goal = something next
to ORB that is intraday (no swaps) or cheap to hold, on different hours / markets. Settings FIXED
before results. (1) Turn of the month (`strategies/turn_of_month.py`, long indices day -1..+3,
~4 nights/month): long run on Yahoo with FTMO's index swap (3.7 bp/night), 7 indices, A = 2005-24:
Sharpe -0.13 full (0.30 no costs, 0.25 no swaps), B 0.57 (1.08 no costs); 6/7 positive in B
but the long run fails -> NO (weak since 2005; swaps take the rest). (2) London breakout on FTMO FX
+ metals (5m, MT5; ORB session "Asia-London" = range 0:00-8:00 London, traded to 16:30 London):
Asian range 1R, Asian range no target, London ORB 60m 1R. Results (14 FTMO markets, A 2019-24 | B,
portfolio Sharpe no costs -> low (2% slippage) -> full (5%)): Asian 1R 1.22 -> -0.79 -> -1.15 |
0.62 -> -1.49 -> -1.83; Asian no target 1.25 -> -0.18 -> -0.46 | 0.60 -> -0.98 -> -1.27; London
ORB 1R 1.33 -> -1.42 -> -1.92 | 1.09 -> -2.60 -> -3.15. A real gross edge, but FX moves are too
small per trade for the costs (same as ORB on FX: edge/cost ~1x) -> NO. (FTMO's XAUUSD 5m covers
only ~1 year here.) Conclusion: no second strategy found; ORB stays alone. Lesson: on FTMO, an
intraday edge must be several bp per trade; FX breakouts make ~1 bp.
**Decision 2026-12-02: keep all three ORB legs (equal-risk weights).** EWG alone looked best in the
ETF backtest (Sharpe 1.05 vs portfolio 0.94), but picking the best leg in hindsight is selection
bias, EWG overstates GER40 (FTMO's own GER40 gross edge 1.20 bp vs EWG 3.73 bp), and the legs are
nearly uncorrelated. Revisit the weights only with per-market real costs from the fill report.
**Cost decision table (2026-12-02, `python -m quantlab.cost_decision`):** the robot's portfolio
(ETF stand-ins, 2016-today) costed at 0.5-4 bp per round trip (+ the "assumed" 0.4 bp + 5% row),
each through the prop check (2x) and the plan (2x, 1x after -4%, then 1x). Turns the fill report's
"cost per round trip" straight into buy / don't buy. Results (Sharpe; 2x pass/fail; plan funded in
24 mo; plan net EUR): 0.5 bp 1.72, 96/2%, 90%, 10,548 | 1 bp 1.44, 90/4%, 82%, 8,032 | 1.5 bp 1.16,
81/7%, 69%, 5,679 | 2 bp 0.88, 69/12%, 55%, 3,615 | 2.5 bp 0.61, 53/22%, 40%, 1,965 | 3 bp 0.33,
38/33%, 27%, 791 | 4 bp -0.23, 14/57%, 10%, -479. "Assumed" (0.4 bp + 5%) = 0.94 ~ 1.9 bp.
Each +0.5 bp costs ~0.28 Sharpe. **Decision rule (set before the fill report):** real cost per round
trip <= 2 bp -> buy (plan as is); 2-2.5 bp -> buy only at the plan's size, no increase; > 2.5 bp ->
don't buy (cut costs first: drop the dearest market / check slippage). Caveat: the table uses the
ETF edge; FTMO's own GER40 edge looked smaller in 2026, so prefer the cautious side of the rule.
**ORB narrative ranking (2026-12-02, built; results pending; `python -m quantlab.orb_narrative`):**
the user's idea: rank ORB trades by the higher-timeframe narrative and size them (risk more WITH the
trend) instead of filtering. Score per day from yesterday's close and earlier (no look-ahead, tested):
4 votes (price vs 50-day avg, 20-day move, weekly close vs 10-week avg, daily regime layer) averaged
-1..+1; alignment = score x side: with >= +0.5, against <= -0.5. FIXED before results: step 1 =
edge per trade by alignment (A 2017-24, B 2025+); step 2 = sizing 1.5 / 1 / 0.5 rescaled to the
same average size, portfolio after 2 bp per round trip. Lives only if "with" beats "against" in
BOTH periods and the sizing beats the plain robot in both, on all 11 and on our 3.
Results (edge bp per trade before costs, A | B): all 11: with 3.39 | 4.74, neutral 2.96 | 0.61,
against 2.66 | 3.29 (with - against +0.7 | +1.5, inside the noise of +/-1.2-3.0); sizing after 2 bp:
Sharpe 0.41 | 0.34 -> 0.41 | 0.34 (no change). Our 3: with 5.56 | 2.90, against 1.48 | 3.84 (A
strongly with, B REVERSED); sizing 0.84 | 1.13 -> 1.11 | 1.06. Fails the rule (B worse on our 3, no
gain on 11) -> NOT adopted. Lesson: ORB's edge is nearly direction-neutral; the higher-timeframe
trend adds at most ~1 bp per trade, too little and too unstable to size on.
**MiniRocket sequence test (2026-12-02, built; results pending; `python -m quantlab.orb_rocket`):**
do short-term chart SHAPES before 10:30 predict which robot ORB trades work? Input per trade: the
last 90 regular 5m candles before 10:30 (side-adjusted move / candle height / volume, each scaled to
its own window; no look-ahead, tested). MiniRocket in numpy (84 kernels, 5 spacings, 2 biases, 3
lines = 2,520 features) + ridge; vs a SIMPLE ridge on 8 plain window numbers. FIXED: train 2017-24,
judge 2025+, win = gross > 2 bp; AUC + edge kept at best 80/60/40% (cut-offs from training). Lives
only if MiniRocket clearly beats the simple model AND the AI filter's ~0.54 on 2025+.
Results (11 ETFs, ~24k trades): MiniRocket AUC 2025+ 0.496 (coin flip); edge per trade kept
all -> 80 -> 60 -> 40%: TRAINING years 3.02 -> 5.66 -> 7.97 -> 9.93 bp, but 2025+ 3.55 -> 2.58 ->
1.47 -> 1.75 (WORSE than taking all) = textbook overfitting (it memorised 2017-24 noise). Simple 8
numbers: AUC 0.513, 2025+ 3.55 -> 3.04 -> 3.48 -> 3.58 (nothing). Our 3: AUC 0.517 / 0.515, noisy.
-> NO. Short-term chart shapes before 10:30 carry no usable information about ORB outcomes. The
AI filter (0.54, higher-timeframe context) stays the only model with out-of-sample skill (shadow).
**Idea search closed for now (2026-12-02):** exits (1R adopted), entries, second strategy (TOM,
London breakout), narrative sizing, MiniRocket all tested. Next decision = the fill report.
**Futures track (2026-12-02):** moved to its own log, docs/FUTURES_LOG.md (code: quantlab/futures/).
This log stays the CFD / FTMO track.
**Limit-order entries (2026-12-02, built; results pending; `python -m quantlab.orb_limit`):** could
limit orders cut costs? Estimate: entry half-spread (~0.35 bp) + entry slippage (~0.5 bp) = ~0.85 of
the ~1.9 bp round trip; if trades stayed the same: ~1.0 bp -> return/yr 1x 3.8 -> ~5.9%, Sharpe 0.94
-> ~1.44 (decision table). Risk: adverse selection (a limit at the edge fills only on a retest; the
breakouts that run away are ORB's best). Own simulator (stop variant = the robot's ORB trades
exactly, tested). FIXED: stop (today) vs hybrid 15m (limit at the edge 15 min after the break, else
market at the next open, full cost) vs retest to 12:00 (limit only); limit fill = traded THROUGH by
0.25 bp (break candle: only if it closes back through); fill candle touching the stop = stopped.
Costs: stop/market 1.9 bp, limit 1.9 - 0.85. Plus the direct check: today's trades split into
retested within 15 min vs ran away (gross edge). Stop-limit cap NOT tested: 5m candles can't see
whether a fast break skips the cap (the fill report's per-fill slippage will size that).
Results: a retest limit fills ~60-83% of breakout days. ADVERSE SELECTION is total: today's trades
that retest the edge within 15 min (73-79% of them) have gross edge -2.4 | -2.3 bp (all 11, A | B)
and -1.4 | -1.1 (our 3); the ones that run away (21-27%) +17.7 | +22.5 and +18.7 | +23.3 bp. ORB's
whole edge is the ~quarter of breakouts that never look back. Per trade, our 3, gross A | B: stop
+3.62 | +4.09; hybrid 15m -0.37 | -0.45; retest to 12:00 -1.15 | -0.99 (negative BEFORE costs).
Portfolio Sharpe our 3: stop 0.89 | 1.17, hybrid -0.99 | -0.87, retest -1.15 | -0.82. -> NO. Stop
orders are right for ORB; the cost that matters is slippage on the fast runaway fills (fill report).
**Exit on retest (2026-12-02, built; results pending; `python -m quantlab.orb_retest_exit`):** follow-up:
after the normal stop entry, a protective stop just back through the range edge (0.25 bp) for the 15
minutes after the entry candle; hit -> out near break-even. FIXED: today vs retest exit 15m vs edge
stop all day (reference). Same simulator ("today" = robot trades, tested); cost 1.9 bp every trade.
Expectation: small or negative (break-even / middle stop failed before; the retested group's -1.4
bp average includes later winners that the exit would cut).
Version 1 results looked too good (our 3: Sharpe 0.89 | 1.17 -> 3.01 | 2.63, all-day edge stop 3.90 |
3.57; 35-50%/yr at 10% vol; win rate 10-18%; gross edge 3.6 -> 4.4 bp) and were FLAWED: the edge
stop sat 0.25 bp from the entry, INSIDE FTMO's spread (US100 ~0.5 bp, gold ~0.9 bp: it would trigger
at once on a CFD; ETF trade prices can't show bid/ask), and the entry candle was judged in the
optimistic direction (only a close back through counted). The 10%-vol scaling also hid big leverage
(~90% of trades end near 0). Version 2 (FIXED before rerunning): edge stop 1 bp and 2 bp beyond the
edge, placed at the entry candle's close (close already through -> out at the next open), 15 min;
reference all-day 1 bp; adds "x today's size" (leverage behind the 10%-vol scaling). Lesson: tight
stops on candle data need a bid/ask buffer and a pessimistic intrabar rule.
Version 2 results: gross edge per trade, our 3, A | B: today +3.62 | +4.10; retest exit 1 bp +2.38 |
+2.06; 2 bp +2.17 | +2.12; all-day 1 bp +2.35 | +1.72 (all 11: 3.03 | 3.56 -> ~2.1-2.5). Portfolio
Sharpe our 3: today 0.89 | 1.17 -> 0.69 | -0.06 (1 bp), 0.43 | -0.03 (2 bp); all 11 negative. -> NO.
The version-1 "Sharpe 3-4" was entirely the artifact (stop inside the spread + optimistic entry
candle). With realistic fills the exit cuts too many of the runaway winners, which wobble back a
bp or two before running. ORB exit/entry search closed again; next = fill report.
**Early live fills (2026-12-03, server robots, first days; small sample):** cost so far per round
trip (spread both ways + entry slippage + commission): GER40 ~0.65 bp (spread 0.66, slip -0.01),
US100 ~0.23 bp (spread 0.54, slip -0.31: favourable, luck), XAUUSD ~1.24 bp (spread 0.96, slip
+0.14, commission +0.14) vs assumed 0.96 / 1.05 / 1.53. Weighted by the robot's weights ~0.8 bp vs
~1.2 assumed by ftmo_orb (and ~1.9 in the "assumed" Portfolio-page setting). Exit slippage (stop
losses) not yet in. Decision table at ~0.8-1.0 bp: Sharpe ~1.45-1.55, 1x ~6-6.4%/yr, 2x pass ~90-93%
/ fail ~3-4%, plan net ~EUR 8,000-9,100. Too early to decide (rule: full report, ~2 weeks).
**Plan comparison at measured-like costs (2026-12-03, Portfolio page, ETF stand-ins 2016-2026, custom
spread 0.5 = 1 bp round trip, slippage 0, impact 0):** Sharpe 1.44, 5.8%/yr at 1x, DD -5.6% (matches
the decision table). Plans (funded <=12 / <=24 mo, net, bad 10%): 2x (1x after -4%) -> 1x 40% / 81%,
EUR 8,016, +556; 3x -> 1x 71% / 96%, 10,292, +3,680 (3x challenge pass 87% / fail 13%).
Stress test at 1.5 bp (spread 0.75): 2x cushion -> 1x 30% / 69%, 5,684, -540; **3x -> 1x 61% / 91%,
7,942, +1,668, funded lost 1%**; 3x cushion -> 2x 49% / 75%, 13,292, -540 ... +27,815, funded lost 14%
(2x history DD -12.3% > FTMO's 10%). MT5-ticker runs cover 2026 only (289 days): bootstrap from one
good year gives a positive "bad 10%" - use the ETF version for probabilities.
**Candidate plan (pending the full fill report): 3x challenge -> 1x funded** (robust at 1 and 1.5 bp);
2x funded only later, after a banked buffer. Trigger: real cost <= ~1.5 bp -> 3x -> 1x; higher ->
rerun the comparison at the real cost.
**Buffer plan (2026-12-03, built; results pending; `python -m quantlab.plan_buffer`):** funded at 1x with
NO payouts until the account is +5% (or +10%), then 2x while that buffer is held (1x below it), paying
out only the profit above the buffer each month. vs 3x -> 1x, 3x -> 2x, 2x cushion -> 1x; at 1 and
1.5 bp; ETF stand-ins 2016-today. prop.Plan got boost_size / boost_buffer (default off: unchanged).
First run: buffer rows identical to 3x -> 1x = BUG (prop.plans rebuilt each Plan and dropped the new
fields); fixed with dataclasses.replace + a regression test through prop.plans. Same run's other rows
are valid: 1 bp: 3x -> 1x net 10,292, bad 10% +3,680, lost 0%; 3x -> 2x 20,525, +7,274, lost 11%;
1.5 bp: 3x -> 1x 7,942, +1,668, 1%; 3x -> 2x 15,851, +3,184, 16%. Buffer results: rerun pending.
Buffer results (fixed): 1 bp: +5% kept net 8,918 (bad 10% -540, lost 0%), +10% kept 4,975; 1.5 bp:
+5% 5,852, +10% 2,609 - below 3x -> 1x, partly because the kept buffer counted as 0 at the 3-year
horizon. Added "unpaid at end" / "net + unpaid" (profit still in the funded account, after split).
Rerun pending. Note: buffer plans never lose a funded account (0-1%, like 3x -> 1x).
**FTMO Challenge Terms and Conditions (version 1 Nov 2026, read 2026-12-04) - what matters for us:**
- 5.3.4 currency conversion adjustment: 0.7% of REALISED P&L (cuts profits, enlarges losses) when a
  position's P&L is in another currency than the account. EUR account: US100 + gold (66% of weight)
  pay it; USD account: only GER40 (33.5%). ORB trade |P&L| ~30-40 bp of the position -> ~0.2-0.3 bp
  per affected trade, ~0.15 bp average (EUR account) vs ~0.07 (USD). Not in our cost tests so far;
  check whether the fill report / trial deals show it. Prefer a USD account currency.
- 7.5 Risk Management Rules: avoid "substantially larger position sizes" or position counts than your
  other trades (on any account) and cumulative exposure in correlated symbols ("Risk per Trade Idea").
  Our sizing is systematic (fixed weights, rule-based cushion); keep size changes rule-based and
  gradual (3x challenge -> 1x funded is a reduction).
- 5.8.4 / 12.1: a phase starts with the first trade; must start within 30 days; withdrawal + refund
  within 14 days only if no trade was opened. 5.8.6: phase judged only when flat (robot is flat daily).
- 13.2.3 inactivity: no trade for 30 days, or a loss of 8-10% held > 30 days -> termination. (The EA's
  8% total-loss guard stops trading at -8%; at that point the challenge is effectively lost anyway.)
- 7.2 personal use only (no third party trading the account); 9.4.6 no automated scraping of the
  website (our dashboard reads MT5, not the website: fine). Max USD 400k simulated capital in total.
- Not in this document: the Forbidden Trading Practices page and the Trading Objectives page - read
  both before buying (EA / news / correlated-symbol rules live there).
**FTMO Forbidden Trading Practices (read 2026-12-04):** fine for the robot: EA hyperactivity limit
(> 2,000 server requests/day; we send a handful), no price-feed exploits, no opposite positions (OCO
pending orders only), no profit-splitting across days, personal use. GREY AREA: "gap trading" =
opening trades when major news is scheduled, or TWO HOURS OR LESS before a market closes for >= 2 h.
Fridays (weekend) for all markets and GER40 daily (break ~23:00-01:15 server, to verify in MT5): ORB
entries after 14:00 NY fall inside by the letter, though the robot is always flat before the close.
Actions: ask FTMO support in writing; test a 14:00 NY entry cut-off ("ORB robot, no entries after
14:00" in intraday_edges). News: choose 2-Step SWING (news + overnight allowed).
**Order choice (2026-12-04):** 2-Step, FTMO Swing (leverage 1:30), USD account currency (0.7%
conversion only on GER40), $100,000, fee EUR 599 (was 540 in our sims; defaults updated).
**14:00 NY entry cut-off (2026-12-04):** costs nothing. All 11: Sharpe 0.58 | 0.52 -> 0.60 | 0.60;
our 3: 0.86 | 1.09 -> 0.84 | 1.11, returns and DD equal. ADOPTED: EA input LastEntryMinutesBeforeClose
= 120 (pending entries cancelled 2 h before the session close, incl. early closes; an open trade
runs on to its stop / target / end of day); cost_decision (and plan_buffer) use entry_until 14:00.
Robot now: 60m range, stop entries, target 1R, skip FOMC, no new entries after 14:00 NY.
**QuantLab Live desktop app (2026-12-04, built):** the user wants a PC app (not a web page) with the
FTMO account and the 3 robots live, reading the SERVER's MT5 (not the home PC). The MetaTrader5 package
only talks to a local terminal, so: live_feed.py on the server (read-only HTTP service, secret key in
header X-Token, bound to the Tailscale private address via live_feed.bat; caches 2 s; records equity
once a minute) + live_app.py on the home PC (pywebview window; a 127.0.0.1 helper fetches the feed with
the key so the page never sees it; --demo, --browser). Shows: balance / equity / today / total / target
progress / trading days, FTMO limits and robot guards (room left), session times (your clock), next
FOMC and holidays, 3 live 5-min charts with range, pending orders, entry / SL / TP and trade markers,
robot status per chart (incl. an alert if no orders and no trade in the trading window), account
curve + today's minute-by-minute equity, costs vs the decision rule, shadow verdicts, trades table.
Live on 2026-12-04 (home PC <- server over Tailscale, feed bound to the server's MagicDNS name):
trial 80,000 -> balance 81,040, +1.10%, 4/4 trading days, 8 trades, cost 0.75 bp. GER40 broke down
only after 20:00 CET -> cut-off worked. Fix: charts re-fit when much more history arrives (US100 had
fitted to the first ~17 candles while MT5 was still loading history).
**Phone app (2026-12-04, built):** the same dashboard as an installable web app (PWA), served by the
feed: /app (login once with the key -> HttpOnly cookie derived from the key, so a new key logs all phones
out; wrong key = 1 s delay), /app/data, manifest + PNG icons (drawn in pure Python) + pass-through
service worker; web/live.html got a phone layout (one column) and a configurable data URL. HTTPS for
full-screen mode via `tailscale serve --bg 8765` (live_feed.bat now runs the feed on 127.0.0.1 and
publishes it with tailscale serve; the PC app then uses https://<server>.<tailnet>.ts.net).
Working end to end on 2026-12-04: tailscale serve enabled (one-time approval link), login page over
HTTPS, phone app installed on the home screen, PC app on the https address.
**ORB calendar buckets (2026-12-04, built; results pending; `python -m quantlab.orb_calendar`):** the
user asks whether holidays / weekdays are worse. Robot trades (60m, 1R, skip FOMC, cut-off 14:00)
labelled with NYSE calendar facts: weekday, day before / after a holiday, early close, Christmas-New
Year (24 Dec-2 Jan), options expiry (3rd Fri), quarterly expiry, first / last day of month, summer
(Jul-Aug), December. Per bucket: edge per trade and difference vs all other trades with t, A and B.
FIXED before looking: ~15 buckets -> ~1 |t|>2 by chance; SKIP CANDIDATE only if worse in A AND B with
t <= -2 in A and a plausible reason; a candidate then gets its own skip test before any robot change.
Results: NO candidate. All 11 (edge bp, vs rest, t; A | B): Christmas-New Year -5.33, -8.55, t -3.1 |
+5.54, +1.84, +0.2 (B = 64 trades, 2 seasons) -> fails the B condition; our 3: -5.61, t -2.0 | -2.60,
t -0.9 (17 trades). Other |t| > 2 look like chance (sign flips between periods): Tuesday A +3.3 / B
-1.1, Wednesday A -2.3 / B +1.0, last day of month (our 3) B +2.8. Holidays, early closes, expiries,
weekdays, summer, December: nothing consistent. Christmas week = the one plausible effect (thin
markets) but B is too small to confirm -> robot unchanged; watch list. Practical note: CFD spreads
widen over the holidays, so pausing the robots 24 Dec - 2 Jan is a cheap cost/risk choice (~6
trading days), not an edge claim.
Entry time (added 2026-12-04, results pending): orb_calendar also splits by entry time NY 10:30-10:45,
10:45-11:00, 11:00-12:00, 12:00-13:00, 13:00-14:00 with the same rule (worse in A and B, t <= -2 in A).
Known so far: "none after 12:00" was worse; "none after 14:00" neutral.
Results (edge bp A | B, t vs rest): all 11: 10:30-10:45 +2.47 | +2.46 (t -1.3 | -1.4, half the trades),
10:45-11:00 +2.34 | +2.55, 11:00-12:00 +5.17 | +5.71 (t +2.8 | +1.2, best in both), 12:00-13:00 +2.42 |
+9.29, 13:00-14:00 +1.46 | +2.72. Our 3: no consistent pattern (10:30-10:45 +4.04 | +2.35; 13:00-14:00
-1.49 | +11.50, flips). No candidate: every slice is positive before costs in both periods on all 11.
Mild, consistent hint (all 11 only): breaks that come 30-90 min after the range (11-12) are a little
better than immediate ones; not actionable (sizing by time = fitting, and our 3 don't show it).
**Robot incident check (2026-12-04 evening):** the user saw only 1 of 3 trades in MT5's History tab.
Experts log: all 3 traded and closed (XAUUSD TP 17:16, GER40 stop/target 19:05 = +144.22, US100 closed
end of day 21:58 "at 0.00"). MT5's deal history on the terminal had not caught up (balance included
GER40, the deal list did not) -> History tab and the app's trades list both missed the trades; the
app therefore wrongly showed GER40 as "no breakout". Hardening anyway: (1) EA retries a position that
should be closed (after the end-of-day close, or a leftover) every 30 s, also on FOMC days / holidays
(before: one attempt, then only at the next New York day -> a failed Friday close would sit over the
weekend); (2) EA logs FTMO's answer to a close instead of "at 0.00"; (3) app alert "STILL OPEN after
the close". Reinstall the EA on the server (git pull + quantlab.mql5 install).
**Weights check (2026-12-04, built; results pending; `python -m quantlab.weights_check [--cost GER40=..]`):**
each market charged its OWN live cost per round trip (dashboard, 8 trades: GER40 0.44, US100 1.11, gold
0.81 bp); sets: current 33.5/25.6/40.8, equal risk recomputed with these costs, less US100 (15%), 50/20/30.
Rule fixed: change weights only if clearly better in BOTH periods AND ~20+ live trades per market.
Results (Sharpe A | B, return/yr 1x A | B, worst DD, 3x->1x funded 12 mo, net, bad 10%): current 1.50 |
1.80, 6.0 | 7.8%, -5.4%, 72.8%, 11,076, 4,550; equal risk (these costs) 32.6/23.8/43.4 ~ same; less
US100 38.3/15/46.6 1.58 | 1.89, 6.1 | 8.3%, -4.8%, 73.0%, 11,279, 4,689; 50/20/30 1.61 | 1.92, 7.0 |
8.4%, -5.0%, 79.2%, 13,009, 5,911. Reading: the cost-driven tilt (less US100) helps a little (+0.08
Sharpe); 50/20/30's extra gain comes mostly from more EWG, whose backtest edge overstates FTMO's GER40
(1.2 vs 3.7 bp gross in 2026) -> hindsight, not cost. Decision: start with the current weights;
after ~20 live trades per market, if US100 stays clearly the dearest, move to "less US100".
**Portfolio page: cost per leg (2026-12-05):** each leg has an optional "Cost bp/trip" (its own cost
per round trip, e.g. the robot dashboard's live cost: GER40 0.49, US100 1.30, gold 0.81 bp after 10
trades); empty = the page's Costs setting. Charged half per fill, no extra slippage / impact /
commission; overnight swaps still from the page's setting (portfolio.leg_costs). Prop check and plans
use the same legs.
First run (user, 2026-12-05; EWG/QQQ/GLD 33.5/25.6/40.8, costs 0.49/1.30/0.81 bp, 14:00 cut-off, all
history 2016-2026): Sharpe 1.50, 6.1%/yr at 1x, DD -5.4% (legs: EWG 1.54, QQQ 0.62, GLD 0.80). Prop:
1x pass 70%, 2x 92% / fail 3%, 3x 88% / fail 12%. Plans: 3x -> 1x funded 12 / 24 mo 72% / 96%, median
8.3 mo, net EUR 10,762, bad 10% +4,218, funded lost 0%; 3x -> 2x 72% / 96%, 21,476, bad 10% +8,373,
lost 11%; 2x -> 1x 43% / 86%, 8,831. Matches weights_check. Still: 10 live trades; EWG overstates GER40.
Same with 38/15/47 ("less US100"): Sharpe 1.59, 6.3%/yr, DD -4.9%; 2x pass 93% / fail 2%, 3x 89% / 10%;
3x -> 1x 72% / 97%, net 11,044, bad 10% +4,500, lost 0%; 3x -> 2x net 22,048, lost 9%. Small, consistent
gain everywhere (also both periods in weights_check: 1.50|1.80 -> 1.58|1.89). Switch stays conditional
on ~20 live trades per market confirming US100 as the dearest.
**Event-day test (2026-12-01):** events/ folder (tracked): fomc.csv = 91 official FOMC decision dates
2016-2026 from federalreserve.gov (statement links; 8/yr + 3 unscheduled; spot-checked). BLS
(CPI, jobs report) refuses scripts -> not circumvented; the user saves the two BLS archive pages in a
browser and imports them (`python -m quantlab.events import-bls cpi.htm empsit.htm`; release dates
come from the archive file names). Test: `python -m quantlab.orb_events` (ORB 60m edge per trade on
FOMC / day after / CPI / NFP / normal days, A vs B, all markets and EWG+QQQ+GLD).
**Result (2026-12-01, BLS pages saved by the user and imported: CPI/NFP 2008-2026):** all markets,
edge per trade A | B: normal day +2.97 | +4.05; **FOMC day -6.33 (+/-5.9, 35% wins) | -13.43
(+/-11.0, 33% wins)**; day after FOMC +3.84 | -7.18; CPI +3.95 | -1.20; NFP +0.80 | -0.98. Our 3
markets FOMC -4.98 | -1.43 (noisy). FOMC was named BEFORE looking (14:00 decision inside the
trade): consistent in both periods, beyond the +/- range. Skipping FOMC days (~3% of trades) lifts
edge per trade ~2.62 -> 2.93 (A) and ~2.69 -> 3.23 bp (B). CPI/NFP/day-after: no consistent effect,
no rule. **Adopted 2026-12-01 (user's OK):** robot input SkipFOMC = true (US session only; FOMC dates
2016-2027 compiled into QuantLabCalendar.mqh as QL_FOMC from events/fomc.csv; warns when the list
runs out -> `python -m quantlab.mql5 calendar` + reinstall). QuantLab ORB strategy: "Skip FOMC days"
setting (default off, for comparisons) and "FOMC" marks on the chart.
Portfolio effect (intraday_edges, full costs, A | B): EWG+QQQ+GLD Sharpe 0.69 -> 0.76 | 0.86 -> 0.89,
return/yr (10% vol in A) 6.6 -> 7.4% | 8.9 -> 9.4%, worst DD -14.3 -> -13.9% | -10.1 -> -9.4%.
All 11 markets: Sharpe 0.41 -> 0.52 | 0.11 -> 0.33, markets positive in B 5 -> 8. Gains come from
the stock indices (QQQ 0.35 -> 0.48, EWG 0.77 -> 0.88); gold slightly worse (0.27 -> 0.18 | 0.54 ->
0.51, noise) - kept one rule for all (no per-market tuning).
Environment: www.bls.gov and www.federalreserve.gov added to the cloud environment's allowed hosts.

---

## Key findings (the lessons)

1. **FTMO swaps kill multi-day holds.** Long US indices pay ~9.2-9.4%/yr, GER40 ~7.3%, gold
   ~7.5%; most FX pairs charge on both sides. A strategy in a position most nights loses
   0.5-1.0 Sharpe to swaps (daily edge finder). On FTMO, only intraday (flat at close) is viable
   unless an edge is huge.
2. **The famous index-timing edges are fading.** ORB on QQQ: Sharpe 1.23 (2021-24) -> 0.49 (2025)
   -> -0.48 (FTMO US100, 2026). IndexDip and DE40 ORB also weak in 2025-2026.
3. **Single-market results are noise; portfolios across unrelated markets are what's real.**
   ORB on 11 ETFs before costs: Sharpe 1.49 (2017-24) and 1.16 (2025+); single markets -0.3 to 0.8.
4. **For ORB, costs decide everything.** Same 11-ETF portfolio: no costs 1.49 / 1.16, low costs
   (0.25 bp + 2% slippage) 1.00 / 0.65, full (0.5 bp + 5%) 0.43 / 0.05.
5. **Simple trend following has no edge on FTMO's markets 2019-2024 even before costs**
   (portfolio Sharpe -0.18 to -0.65 gross). Professional trend funds earned largely in bond/rate
   futures, which FTMO doesn't offer.
6. Spreads matter little for daily strategies; slippage and swaps are the big costs.

---

## Experiments (newest first)

### FTMO ORB check (`python -m quantlab.ftmo_orb`), 2026-11-26
Edge per ORB trade (ETF stand-in, 2017-today, gross) vs FTMO's real cost per trade
(per-candle spread + 2% slippage):

| FTMO market | ETF | edge bp | cost bp | edge/cost | FTMO's own gross edge bp |
|---|---|---|---|---|---|
| GER40.cash (US session) | EWG | 3.73 | 0.96 | 3.9x | 1.20 (2026) |
| US100.cash | QQQ | 2.76 | 1.05 | 2.6x | 0.61 (2026) |
| XAUUSD | GLD | 2.99 | 1.53 | 2.0x | 0.72 (FTMO history) |
| US500.cash | SPY | 1.41 | 1.12 | 1.3x | 1.62 |
| EURUSD | FXE | 1.39 | 1.26 | 1.1x | 0.68 (~22 years) |
| USDJPY | FXY | 1.60 | 1.59 | 1.0x | 0.39 |
| US30 / JP225 / US2000 / silver / oil | | | | 0.8x / 0.9x / 0.5x / 0.1x / 0.2x | |

FTMO half-spreads: US100 0.28 bp, US500 0.39, GER40 0.32, gold 0.47, US2000 1.67, silver 4.5,
oil 4.1. Caveat: EWG is a US-listed ETF (also moves with EUR/USD), an imperfect GER40 stand-in.
FTMO keeps 5m history only for 2026 on indices; FX/metals go back many years.

### Intraday edge finder (`python -m quantlab.intraday_edges`), 2026-11-26
11 ETFs (SPY QQQ IWM DIA EWG EWJ GLD SLV USO FXE FXY), Alpaca 5m 2017-today, flat at close.
Portfolio Sharpe A / B, no costs -> full costs:
- ORB 30m: 1.49 / 1.16 -> 0.43 / 0.05 (low costs 1.00 / 0.65). **Only real edge.**
- First/last half hour: -0.37 / 0.48 -> -3.24 / -3.02. Dead.
- Late-day trend (14:30 signal, hold 15:00-16:00): 0.09 / 0.47 -> -1.77 / -1.32. Dead.
- Gap fade (0.2-1.5% gaps, exit at fill or 12:00): -0.03 / -0.90 -> -0.99 / -1.90. Dead.
- VWAP reversion (0.25 x ADR band): -0.29 / -0.29 -> -1.96 / -1.69. Dead.

### Daily edge finder (`python -m quantlab.edges`), 2026-11-26
46 FTMO markets (FX, metals, energy, indices, crypto, softs), daily, real spreads and swaps,
textbook settings, long/short. Portfolio Sharpe A (2019-24) / B (2025+):

| Strategy | A no costs | A full | B no costs | B full |
|---|---|---|---|---|
| Momentum 12m | -0.18 | -0.94 | 0.36 | -0.62 |
| Momentum 3m weekly | -0.65 | -1.37 | -0.15 | -1.03 |
| Donchian 55/20 | -0.43 | -0.91 | -0.09 | -0.71 |
| Donchian 20/10 | -0.31 | -0.88 | -0.19 | -1.36 |

Only metals positive in B (gold's 2025-26 bull run; negative in A). Verdict: no.

### IndexDip on FTMO daily data, 2026-11-26
Before costs, 2018-24 vs 2025+: US500 +6.0% vs +3.4%/yr, US100 +13.9% vs +2.2%, GER40 +2.1% vs
-4.5%. Swaps (~2%/yr at its time in market) leave ~0 or negative in 2025+. Verdict: no.

### ORB year by year, 2026-11-25
- QQQ (spread 0.3 bp): 2021-24 Sharpe 1.23 (+14.6%/yr), 2025 0.49 (+5.1%).
- FTMO US100 2026 (real spreads): -0.48 (-5.6%/yr, -1.3% before costs).
- DE40 Europe session (MetaQuotes data): 2021-24 0.47, 2025 -0.40, 2026 0.23.
- So the US100 + DE40 ORB portfolio was ~flat in 2025-2026. **Challenge plan on it cancelled.**

### MQL5 EA verification, 2026-11-25
`QuantLabORB` compiled with 0 errors. Strategy Tester US100.cash May-Jul 2026, Weight 1:
59 trades, 39% winners, -8% then the total-loss guard stopped it (as designed). QuantLab on the
same period: 50 trades, about -10%. Times (16:30-17:00 server = 9:30-10:00 NY), OCO, stops,
sizing and the 15:58 flatten all verified in the journal.

### Earlier (before 2026-11-25), short version
- Portfolio QQQ ORB + DE40 ORB 50/50: Sharpe 0.89 (2016-2026 overall), correlation -0.01,
  drawdown -12.6%. Challenge plan chosen: 2x size in the challenge (1x after -4%), 0.75x funded:
  funded within 24 months 73%, net about EUR 6.7k. **Superseded:** the edge was weak in 2025-26.
- QQQ ORB rr=0, 5 years, FTMO-like costs: Sharpe 0.92, but negative in 2026.
- Failed: intraday momentum (first/last half hour), FVG (walk-forward), trend legs on CFDs
  (swaps), JP225 ORB, US2000 ORB, UK100 (MetaQuotes data too patchy: 479 of 1,208 days).
- GLD SMA 25/150 and 4h scans, MTF RSI, FVG with trend filter: nothing robust out of sample.

---

## Decisions

- **Prop firm:** FTMO 2-Step Swing, 100K (researched FTMO and The5ers). Swing allows weekend
  holds; swaps still apply. FTMO Futures: no swaps but must be flat by 16:10 NY, end-of-day
  trailing drawdown (~4-6%), NinjaTrader/Tradovate/TradingView (no MT5): not useful for now.
- **Run live trading in the cloud:** the user can't keep their PC on, so the MQL5 EA runs on
  MetaQuotes' built-in VPS. Activate the VPS only once a strategy is worth running.
- **Data:** FTMO 5m history only covers 2026 for indices, so long-run intraday tests use Alpaca
  ETFs (5m since 2016) as stand-ins; daily FTMO history goes back to 2017-2018.
- **Dukascopy:** its data API sits behind a web firewall; we don't circumvent it. Use the CSV
  importer (`python -m quantlab.importer`) with manual exports instead.

---

## Fixes worth remembering
- Slippage was 5% of the WHOLE candle's range, overstating costs on daily/hourly candles ~10x;
  now 5% of a 5-minute candle's range on every timeframe (2026-11-26).
- MT5 loading now falls back to saved candles when the connected broker doesn't know the
  symbol (e.g. DE40 saved from MetaQuotes while logged into FTMO).
- EA: automatic magic number is unique per symbol, so several charts can run at once.
- Chart drawing tools (2026-11-29): "✎ Draw" on the chart page: path, line, rectangle, horizontal
  line, eraser, magnet (snaps to O/H/L/C), saved per ticker+timeframe in the browser; "Copy" gives
  exact times and prices as text, so the user can show precisely how they read a chart.
  Hold Ctrl (as in TradingView): the crosshair and clicked points stick to the nearest O/H/L/C.
  Lightweight Charts' own click events drop clicks; the tools listen to the mouse directly.
- Chart lines with gaps (e.g. a stop-loss line between trades) were joined by a slanted line:
  Lightweight Charts 5 joins across empty points. Now the connecting piece is transparent.

## How to run things (user's PC, PowerShell, in the repo folder)
- Update: `git pull`. App: `.\start.bat` (PowerShell needs the `.\`; or double-click it).
  Close any running QuantLab window first: otherwise the old app keeps port 8000 and new pages say "Not found".
- MT5 data: `.venv\Scripts\python -m quantlab.mt5 download US100.cash` (MT5 open, logged in).
- A/B test: `.venv\Scripts\python -m quantlab.compare MT5:US100.cash 5m "OpeningRangeBreakout rr=0" --from 2026-01-01`
- ORB in-play test: `.venv\Scripts\python -m quantlab.orb_inplay [--cost 1]`
- AI dataset: `.venv\Scripts\python -m quantlab.ai_dataset build` then `... scan`
- AI model: `.venv\Scripts\python -m quantlab.ai_model [--cost 1.5]` (needs scikit-learn)
- ORB meta-labelling: `.venv\Scripts\python -m quantlab.orb_meta` (needs the AI datasets)
- Event calendars: `python -m quantlab.events [import-bls cpi.htm empsit.htm]`; ORB on event days: `python -m quantlab.orb_events`
- ORB filter shadow mode: `python -m quantlab.orb_shadow train|today|report` (server; daily task)
- Narrative test (sweep + fast flip): `.venv\Scripts\python -m quantlab.narrative [--ltf 15m --htf 4h]`
- Leg events (50% retracement outcomes): `.venv\Scripts\python -m quantlab.leg_events [--leg 1h --context 1d]`
- Journal / day replay: page /journal (or `.venv\Scripts\python -m quantlab.journal [US100.cash 2026-12-01]`); lessons: page /learn
- Fill report (real slippage of the robot's trades): `.venv\Scripts\python -m quantlab.fills [--days 30]`
- Robot dashboard (live, read-only): on the home PC, MT5 logged into the FTMO demo with the INVESTOR
  (read-only) password, `.\start.bat`, then http://127.0.0.1:8000/robots
  (or `.venv\Scripts\python -m quantlab.robots` as text)
- Edge finders: `python -m quantlab.edges`, `python -m quantlab.intraday_edges [--only ORB]`,
  `python -m quantlab.ftmo_orb`.
- EA: `.venv\Scripts\python -m quantlab.mql5 install` (copies + compiles into MT5).
- Python live trader (needs PC on): `python -m quantlab.live init|run --dry-run|status|stop`.
