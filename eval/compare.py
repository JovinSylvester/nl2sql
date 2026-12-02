"""Compare a predicted result set with a gold result set.

Rules (deliberately lenient on presentation, strict on content):
  - Values are normalised: numbers (and numeric strings like '2025' or '01')
    become floats rounded to 2 dp, strings are stripped.
  - Column names and column order are ignored. Extra predicted columns are fine
    (e.g. an id the gold query did not select).
  - Each required gold column must be matched by a predicted column. As a
    fallback, two adjacent text columns joined with a space can match
    (FirstName, LastName  vs  'FirstName LastName').
  - Then the projected rows must match: as a multiset, or in order if `ordered`.
  - `subset` mode (for ties): projected rows must be a non-empty subset of the
    gold rows, with `expected_rows` rows if given.
"""
from collections import Counter


def norm(v):
    if v is None:
        return None
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, (int, float)):
        return round(float(v), 2)
    if isinstance(v, str):
        s = v.strip()
        try:
            return round(float(s), 2)
        except ValueError:
            return s
    return v


def _candidate_columns(cols: list[list]) -> list[list]:
    """Predicted columns, plus adjacent text-column pairs joined by a space."""
    cands = list(cols)
    for a, b in zip(cols, cols[1:]):
        if all(isinstance(x, str) or x is None for x in a + b):
            cands.append([f"{x} {y}" if x is not None and y is not None else None for x, y in zip(a, b)])
    return cands


def _columns(rows):
    return [list(c) for c in zip(*rows)] if rows else []


def compare(gold_rows, pred_rows, ordered=False, match_cols=None, subset=False, expected_rows=None):
    gold_rows = [[norm(v) for v in r] for r in gold_rows]
    pred_rows = [[norm(v) for v in r] for r in pred_rows]

    if subset:
        if not pred_rows or (expected_rows and len(pred_rows) != expected_rows):
            return False, f"expected {expected_rows or 'some'} rows from the tied set, got {len(pred_rows)}"
    elif len(gold_rows) != len(pred_rows):
        return False, f"row count {len(pred_rows)} != gold {len(gold_rows)}"
    if not gold_rows:
        return True, "both empty"

    gold_cols = _columns(gold_rows)
    need = match_cols if match_cols is not None else list(range(len(gold_cols)))
    gold_proj = [tuple(r[i] for i in need) for r in gold_rows]
    cands = _candidate_columns(_columns(pred_rows))

    def col_ok(g, p):
        if subset:
            return not (Counter(p) - Counter(g))      # p ⊆ g (multiset)
        return Counter(g) == Counter(p)

    options = [[j for j, p in enumerate(cands) if col_ok(gold_cols[i], p)] for i in need]
    if any(not o for o in options):
        missing = [i for i, o in zip(need, options) if not o]
        return False, f"no predicted column matches gold column(s) {missing}"

    # Try each assignment of predicted columns to gold columns (tiny search space).
    for combo in _assignments(options):
        pred_proj = [tuple(cands[j][r] for j in combo) for r in range(len(pred_rows))]
        if subset:
            if not (Counter(pred_proj) - Counter(gold_proj)):
                return True, "subset of tied rows"
        elif ordered:
            if pred_proj == gold_proj:
                return True, "match (ordered)"
        elif Counter(pred_proj) == Counter(gold_proj):
            return True, "match"
    return False, "columns match individually but rows differ" + (" (check order)" if ordered else "")


def _assignments(options, used=()):
    if not options:
        yield ()
        return
    for j in options[0]:
        if j not in used:
            for rest in _assignments(options[1:], used + (j,)):
                yield (j,) + rest
