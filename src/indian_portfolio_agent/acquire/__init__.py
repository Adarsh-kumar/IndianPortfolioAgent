"""
Corpus acquisition: discover and download government policy/research documents.

Design rules (they exist so a backtest can trust the corpus):

* Every document gets a manifest row with its *release date* and the basis for that
  date. A backtest must only use documents whose date is known; see ``date_basis``.
* The client identifies itself honestly, honours robots.txt (RFC 9309 semantics),
  rate-limits per host, and stops on access blocks instead of working around them.
* Downloads are validated (real PDF, hashed) and written atomically, so reruns are
  cheap and a block page can never be stored as a document.
"""
