"""Schema catalog + relevant-table retrieval.

Written as if the database had 300 tables: we never send the whole schema.

1. Catalog (built once at startup): for every table we store columns, types,
   foreign keys, a business description, and the distinct values of small
   text columns (so the model knows that 'Jazz' lives in Genre.Name).
2. Retrieval: TF-IDF similarity between the question and each table's text
   card, plus a boost when the question mentions a known column value.
   Top-k tables are kept.
3. Join closure: the foreign-key graph is walked to add the tables on the
   shortest path between any two picked tables, so joins are possible.
   (e.g. Genre + InvoiceLine -> adds Track.)
"""
import re
import sqlite3
from dataclasses import dataclass, field
from itertools import combinations

import networkx as nx
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app import config


@dataclass
class Table:
    name: str
    columns: list  # [(name, type, is_pk)]
    fks: list      # [(from_col, to_table, to_col)]
    description: str = ""
    samples: dict = field(default_factory=dict)  # col -> [distinct values]
    row_count: int = 0

    def card(self) -> str:
        """Compact DDL-like text that goes to the LLM."""
        cols = []
        for name, typ, pk in self.columns:
            s = f"  {name} {typ}" + (" PRIMARY KEY" if pk else "")
            for f_col, t_table, t_col in self.fks:
                if f_col == name:
                    s += f" REFERENCES {t_table}({t_col})"
            if name in self.samples:
                s += "  -- values: " + ", ".join(map(str, self.samples[name]))
            cols.append(s)
        head = f"-- {self.description}\n" if self.description else ""
        return f"{head}TABLE {self.name} (~{self.row_count} rows) (\n" + ",\n".join(cols) + "\n)"

    def search_text(self) -> str:
        words = [_split_ident(self.name), self.description]
        words += [_split_ident(c[0]) for c in self.columns]
        for vals in self.samples.values():
            words += [str(v) for v in vals]
        return " ".join(words)


def _split_ident(s: str) -> str:
    """InvoiceLine -> 'invoice line', BillingCountry -> 'billing country'."""
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", s).replace("_", " ").lower()


class SchemaCatalog:
    def __init__(self, db_path: str = config.DB_PATH, descriptions_path=None):
        descriptions_path = descriptions_path or config.ROOT / "data" / "table_descriptions.yaml"
        try:
            descriptions = yaml.safe_load(open(descriptions_path)) or {}
        except FileNotFoundError:
            descriptions = {}

        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        self.tables: dict[str, Table] = {}
        names = [r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
        for name in names:
            cols = [(r[1], r[2], bool(r[5])) for r in conn.execute(f'PRAGMA table_info("{name}")')]
            fks = [(r[3], r[2], r[4]) for r in conn.execute(f'PRAGMA foreign_key_list("{name}")')]
            row_count = conn.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0]
            t = Table(name, cols, fks, descriptions.get(name, ""), row_count=row_count)
            for cname, ctype, pk in cols:
                if pk or "CHAR" not in ctype.upper() and "TEXT" not in ctype.upper():
                    continue
                n = conn.execute(f'SELECT COUNT(DISTINCT "{cname}") FROM "{name}"').fetchone()[0]
                if 0 < n <= config.SAMPLE_VALUE_MAX_DISTINCT:
                    vals = [r[0] for r in conn.execute(
                        f'SELECT DISTINCT "{cname}" FROM "{name}" WHERE "{cname}" IS NOT NULL '
                        f'ORDER BY 1 LIMIT {config.MAX_SAMPLE_VALUES}')]
                    t.samples[cname] = vals
            self.tables[name] = t
        conn.close()

        # Foreign-key graph (undirected: joins work both ways)
        self.graph = nx.Graph()
        self.graph.add_nodes_from(self.tables)
        for t in self.tables.values():
            for f_col, to_table, to_col in t.fks:
                self.graph.add_edge(t.name, to_table, on=f"{t.name}.{f_col} = {to_table}.{to_col}")

        # Retrieval index
        self._names = list(self.tables)
        self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        self._matrix = self._vectorizer.fit_transform([self.tables[n].search_text() for n in self._names])

    # ---------------------------------------------------------------- retrieval
    def retrieve(self, question: str, k: int = config.TOP_K_TABLES) -> list[str]:
        q = question.lower()
        scores = cosine_similarity(self._vectorizer.transform([q]), self._matrix)[0]
        scored = dict(zip(self._names, scores))

        # Value boost: question mentions a known value (e.g. "Jazz", "Brazil" if sampled)
        for name, t in self.tables.items():
            for vals in t.samples.values():
                if any(isinstance(v, str) and len(v) > 2 and
                       re.search(rf"\b{re.escape(v.lower())}\b", q) for v in vals):
                    scored[name] += 0.5
        # Table-name boost (handles plurals: "customers", "albums")
        for name in self._names:
            if re.search(rf"\b{re.escape(_split_ident(name))}s?\b", q):
                scored[name] += 0.3

        best = max(scored.values())
        picked = [n for n, s in sorted(scored.items(), key=lambda x: -x[1])
                  if s > 0 and s >= config.MIN_RELATIVE_SCORE * best][:k]
        if not picked:  # nothing matched: fall back to the top tables anyway
            picked = [n for n, _ in sorted(scored.items(), key=lambda x: -x[1])][:k]
        return self.join_closure(picked)

    def join_closure(self, tables: list[str]) -> list[str]:
        """Add tables on the shortest FK path between every pair of picked tables."""
        result = list(dict.fromkeys(tables))
        for a, b in combinations(tables, 2):
            try:
                for node in nx.shortest_path(self.graph, a, b):
                    if node not in result:
                        result.append(node)
            except nx.NetworkXNoPath:
                pass
        return result

    def render(self, tables: list[str]) -> str:
        cards = [self.tables[t].card() for t in tables]
        joins = sorted({d["on"] for a, b, d in self.graph.edges(data=True) if a in tables and b in tables})
        out = "\n\n".join(cards)
        if joins:
            out += "\n\n-- Join paths:\n" + "\n".join(f"--   {j}" for j in joins)
        return out
