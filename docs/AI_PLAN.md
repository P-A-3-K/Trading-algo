# AI plan: from raw candles to a calibrated "up or down, and how sure"

The goal: a model that reads the chart the way a trader does and answers, at a given moment,
"from here, does price move up X or down X first?" with an HONEST probability (when it says 60%,
it's right ~60% of the time on years it never saw).

Why a plan: "candles in -> buy/sell out" doesn't work. Raw candles are noise; what a trader uses
are READINGS of them (structure, trend or range, where volume sat, unfilled gaps, untaken levels).
So the system is built in layers. Each layer turns candles into one kind of reading, is drawn
on the chart and checked by eye (does it match how a human reads it?), and only then becomes an
input for the model.

What we already learned (docs/RESEARCH_LOG.md): single readings on their own were coin flips
(50% retracements, sweeps, breaks of structure). If there is an edge, it is in COMBINATIONS and
CONTEXT, which is what the model is for. Expectations: 52-56% on unseen years would be good.

---

## Layers (inputs)

Every layer must be CAUSAL: at each moment it only uses what was known then (tested with the
"cut the data off here and recompute" check). Every layer works on any timeframe, and can be read
from higher timeframes onto a lower one.

| # | Layer | What it tells | Status |
|---|---|---|---|
| 1 | **Structure: candle legs** | the legs a trader draws (colour runs, wick turning points), on several timeframes | built (`strategies/candle_legs.py`) |
| 1b | Swing levels | swing highs/lows ranked by prominence, untaken levels | built (`strategies/swing_structure.py`) |
| 2 | **Regime: trend or consolidation** | is the market trending (which way, how strongly) or ranging (inside which box), as a human would say | built (`strategies/market_regime.py`): Dow theory on major swings (legs, pullbacks < 1.5 ATR merged), break of structure ends a trend; scores: efficiency, structure, compression (ATR 14/100); box + position in it. First version: needs the user's by-eye check |
| 3 | Volume profile | where volume actually traded: point of control (POC), value area, high/low volume nodes; is price inside value, at its edge, in a thin area | built (`strategies/volume_profile.py`): 5-minute approximation (each candle's volume spread over its low-high), regular hours; yesterday's and a 5-session composite POC/VAH/VAL, position vs value (0 = VAL, 1 = VAH), density (thin/thick), developing POC; causal (cut-off test). Data: Alpaca has trades (not order book); refine with 1-minute/trades only if the layer proves useful. CFDs (MT5) have tick volume only |
| 4 | Imbalances: fair value gaps | unfilled FVGs above/below, size, age, partly filled | built (`strategies/fvg_layer.py`): 3-candle gaps >= 0.25 ATR, known at candle 3's close, fill % tracked until filled; per candle nearest open bullish gap below / bearish above (distance, size in ATR, age, fill %), inside flags, open gaps within 3 ATR, new gap; higher-timeframe gaps on a lower chart; causal (cut-off test) |
| 5 | Liquidity | untaken highs/lows nearby, equal highs/lows, recent sweeps | partly (swing levels, narrative test) |
| 6 | Position in the bigger picture | where price sits in the higher timeframe's leg and range (0-1), distance to HTF levels | partly (leg events) |
| 7 | Session and time | time of day, session (Asia/London/NY), opening range, day of week, days to month end | planned |
| 8 | Volatility | ATR now vs normal, range expansion/contraction | planned (part of layer 2) |

## The question (target)

At each decision moment (e.g. when a leg is confirmed, or every 15 minutes in regular hours):
does price move up X or down X first, X = a fixed step sized to normal volatility, before the
session ends (FTMO swaps)? Symmetric, so the baseline is 50%. Variants later: 2:1, or "does the
higher-timeframe leg continue".

## Dataset (built 2026-11-30)

`python -m quantlab.ai_dataset build` -> `data/ai/<TICKER>.pkl.gz` (one row per 15-minute decision
moment 9:45-15:30 NY; target up X / down X first by 16:00, X = 1/4 of the average daily range of
the previous 14 days; ~55 readings from layers 1-4 + context; every input passes the cut-off test).
`python -m quantlab.ai_dataset scan`: each reading's lowest vs highest fifth (boundaries from
2017-24), up-first % in A and B, ranked by the weaker period's spread when both agree.

## The model (built 2026-12-01: `python -m quantlab.ai_model [--cost 1.5] [--all-moments]`)

Logistic regression + gradient boosting (shallow, big leaves) trained on A's decided moments;
report on A and B: accuracy vs naive, log loss, calibration table, trading test (confidence
thresholds 52-60%, one trade per market per day, unclear = -1 R, costs in R), logistic weights.
Saved to data/ai/model_report.txt.

**Result 2026-12-01: no edge on unseen years (worse than naive; boosting overfit). See RESEARCH_LOG.**
Next idea if continued: meta-labelling the ORB trades instead of free prediction.

## The model (plan)

1. Each layer alone first: does it carry any information (2017-24 vs 2025+)?
2. A transparent model (logistic regression): which readings matter, in which direction.
3. Gradient boosting (scikit-learn): combinations. Trained on 2017-24 only.
4. Judged on 2025+: accuracy vs 50%, calibration (said 60% -> was it 60%?), then a trading test
   with FTMO costs, only taking high-confidence moments.
5. Only if that works: deployment. MT5 can run ONNX models inside an Expert Advisor (VPS).

Data: Alpaca 5-minute ETFs since 2016 (SPY QQQ IWM DIA EWG EWJ GLD SLV USO FXE FXY) as stand-ins
for FTMO markets; FTMO's own data for the final cost check.

## Rules

- Draw it before you trust it: every layer gets a chart view and a by-eye check by the user.
- No look-ahead: cut-off test for every layer.
- Thresholds from textbook/common sense or set on 2017-24 only; never tuned on 2025+.
- Regular hours effects only (lesson: extended-hours "edges" were artefacts).
- Record every result (good or bad) in docs/RESEARCH_LOG.md.
