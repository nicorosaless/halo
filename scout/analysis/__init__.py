"""Diagnosis of stored episodes: where a scout loses its reward (CPU only, no model calls).

core.py      counting rules (pure functions, tested in scout/tests/test_analysis.py)
treescan.py  one pass over the eval pack: line counts, issue-term greps, reruns of truncated operations
episodes.py  one pass over the episode records: gold-file funnel, budget use, answer oracles
training.py  reward spans, coverage and diversity of the exploration groups
report.py    tables and the markdown summary
"""
