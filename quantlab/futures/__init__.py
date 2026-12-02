"""The FUTURES track: exchange futures (CME micro contracts) at futures prop firms.

Kept separate from the CFD track (FTMO, MT5, the QuantLabORB Expert Advisor, quantlab/prop.py):
  quantlab/futures/contracts.py   contract specs and real costs per round trip
  quantlab/futures/topstep.py     Topstep's rules (Trading Combine -> Express Funded Account, payouts)
  quantlab/futures/generic.py     a generic futures-prop comparison (typical rules), incl. vs FTMO
Research notes for this track: docs/FUTURES_LOG.md.
"""
