# Futures research log

The FUTURES track: exchange futures (CME micro contracts) traded at futures prop firms. Kept
separate from the CFD track (FTMO, MT5, the QuantLabORB Expert Advisor), whose memory is
docs/RESEARCH_LOG.md. Code: quantlab/futures/ (contracts.py, topstep.py, generic.py).
Same research rules as the CFD track (two periods, realistic costs, no look-ahead, fix choices
before looking). Newest first.

---

## Status (2026-12-02)

Parked: Topstep simulated with its real rules is worse than FTMO for the ORB robot (see below).
Exploratory. The CFD robot on FTMO stays the main path; futures are a possible second track, mainly
because Nasdaq futures are much cheaper to trade (MNQ ~0.5 bp per round trip vs ~1-2 bp on FTMO).
Big practical blocker found: **Topstep forbids automated trading from a VPS / remote server**
("All trading activity must originate from your personal device"; automation only via the
TopstepX API, $14.50/month). The user's robots run on a Contabo VPS because the home PC can't stay on.

---

## Experiments (newest first)

**Topstep with its official rules (2026-12-02, built; results pending; `python -m quantlab.futures.topstep`).**
Rules read from help.topstep.com on 2026-12-02 (pages: Trading Combine Parameters, What is the
Maximum Loss Limit, Express Funded Account Parameters, Topstep Payout Policy, Daily Loss Limit,
Scaling Plan, Pricing and Payment, Commissions and Fees, When and What Products Can I Trade,
TopstepX API Access, Prohibited Trading Strategies):
- Trading Combine 50K / 100K / 150K: target $3,000 / $6,000 / $9,000 (+6%); Maximum Loss Limit
  $2,000 / $3,000 / $4,500, trails the END-OF-DAY balance, hit by any intraday touch (open trades
  count), locks at the starting balance; consistency: best day < 55% of the target (else the target
  rises); min 2 trading days; no time limit; optional Daily Loss Limit $1k / $2k / $3k (stops the day,
  not a failure); max 5 / 10 / 15 minis (10 micros = 1 mini); flat by 3:10 PM CT; futures only.
- Price (Standard path): $49 / $99 / $199 a month, Reset = same price, $149 activation per XFA.
  (No Activation Fee path: $95 / $149 / $229 a month.)
- Express Funded Account: balance starts at $0, MLL at -$2k / -$3k / -$4.5k trailing EOD, locks at
  $0; after the FIRST payout the MLL is $0 permanently. Payouts 50% of the balance per request, 90%
  split; Standard: 5 winning days of $150+ since the last payout, caps $2k / $3k / $5k; Consistency:
  3 trading days and best day <= 40% of profit, caps $3k / $4k / $6k; caps doubled with a DLL added at
  Combine purchase (limited-time offer from June 2026). Back2Funded reactivation $599-829 (not modelled).
- Fees per round trip: MNQ $1.22, MGC $1.92. Products: CME only (no DAX / Eurex).
- Prohibited: VPS / remote servers for order flow; SIM-fill exploitation (scalping algos, tight
  brackets / auto-breakeven to exploit SIM fills; our 1R target is a normal bracket); full max
  position into major news.
Model: ORB robot rules on Nasdaq (MNQ, QQQ stand-in) + gold (MGC, GLD stand-in), equal risk, costs
from contract specs (MNQ ~0.45 bp, MGC ~1.2 bp at today's levels), fixed contracts (results add up
in $). Sizes tried: Combine 0.5-2x, XFA 0.5-1x; both payout paths; with / without DLL. Live Funded
Account call-ups not modelled.
Results (with DLL, 3 years, 2,000 futures; funded 6 / 12 mo; Combines bought; XFAs lost; net $;
bad 10% / good 10%): best = Consistency path, Combine 2x -> XFA 1x: 150K 72% / 94%, 11.8, 3.5,
+3,365, -4,367 / +13,042; 100K +2,953, -1,998 / +9,216; 50K +1,405 (but 50K can't hold the sizes in
whole micros). Standard path is worse (100K -845, 150K -3,614 at 2x -> 1x). Passing the Combine is
easy (+6%, 72% within 6 months at 2x), but the XFA is fragile: payouts take 50% of the balance and
the loss limit sits at $0 after the first payout, so the cushion stays thin and ORB's normal
drawdowns close the account (3-5 XFAs lost and 8-16 Combines bought in 3 years). Whole contracts:
150K holds 1x (1 MNQ + 3 MGC) and 2x (2 MNQ + 5 MGC); 100K only 1.5x.
vs FTMO (CFD track, plan 2x -> 1x, assumed costs): avg EUR 4,029, bad 10% -540, 1.1 challenges.
**Verdict 2026-12-02: Topstep is NOT better for this strategy** (lower average, much worse bad case,
heavy churn) and the VPS ban blocks the current setup anyway. Futures track parked; revisit only for
a firm with static drawdown / no $0 floor after payouts AND that allows VPS automation.

**Futures prop comparison (2026-12-02, built; results pending; `python -m quantlab.futures.generic`):**
FTMO 2-Step 100K (plan 2x -> 1x, assumed costs or --ftmo-cost) vs typical futures one-step
evaluations (50K/100K/150K: +6%, EOD trailing drawdown 4%/3%/3% that stops at the start balance,
daily loss 2%, monthly fee $100/150/200, activation $100, 90% split; ILLUSTRATIVE), same ORB trades.
Futures costs from contract specs at today's levels (2.5 ticks + typical micro commission $1.5 RT):
MNQ 0.50 bp, MGC 1.09 bp, FDXS (micro DAX, Eurex; rarely offered) 1.56 bp vs FTMO ~1.0 / 1.05 /
1.5 bp (+ slippage) -> futures are clearly cheaper only for Nasdaq. Portfolios: Nasdaq + gold (CME),
and + micro-DAX; equal-risk weights. Also checks whole contracts: micro contracts are coarse
(MNQ ~$55k, MGC ~$37k), so a 50K account can't hold the planned sizes (rounds to 0 or 2x too big).
prop.simulate_plan got monthly_fee / activation_fee (FTMO results unchanged).
Results (3-year journey, 2,000 futures; funded in 12 / 24 mo, evaluations, net, net bad 10%, funded
lost): FTMO plan 24% / 58%, 1.1, EUR 4,029, -540, 0%. Futures Nasdaq + gold (CME): 100K 1.5x->0.75x
85% / 98%, 4.1, 6,035, -494, 64% lost; 1.5x->0.5x 85% / 98%, 2.9, 3,977, -278, 23%; 150K 1.5x->0.75x
9,491 (lost 64%), 1.5x->0.5x 6,284 (23%); 50K 1.5x->0.75x 2,947. With micro-DAX: 150K 1.5x->0.75x
11,769, bad 10% +2,599. Why: one step to +6% (vs FTMO +10% then +5%) and cheaper Nasdaq -> funded
3-4x faster; but the 3% trailing drawdown loses many funded accounts (re-bought). Contracts: 100K at
0.75x needs MNQ 0.5 -> 1 (2x too big); only ~150K holds 1-1.5x in whole micros. Caveats: payout
model optimistic for futures firms (consistency rules, payout caps / buffers not modelled), EOD
trailing assumed (intraday trailing is harsher), rules/fees illustrative, needs a new robot (no
MT5; firm must allow automation), micro-DAX rarely offered. Verdict: promising second track
(futures 150K, Nasdaq + gold); FTMO stays the current path. Next: plug a specific firm's real rules.
