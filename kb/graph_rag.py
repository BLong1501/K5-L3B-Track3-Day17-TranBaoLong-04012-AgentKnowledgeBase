"""Part 6 — GraphRAG: answer by walking the knowledge graph, not by ranking chunks.

    seeds     entities/symbols named in the question  +  pages BM25 likes best
    expand    breadth-first walk up to `hops`, skipping structural edges and hub nodes
    textualize  typed facts  "head -[REL]-> tail  (source; evidence)"  + best chunk per reached page

Global/community summaries (Edge et al., 2024) are a stretch goal; this is the *local* variant.

    python -m kb.graph_rag "Can I use the 3D view together with map mode?"
    python -m kb.graph_rag --related "map mode"
"""
from __future__ import annotations

import argparse
import re
from collections import deque
from functools import lru_cache

from . import llm
from .flat_rag import generate
from .graph_build import canon, load
from .retriever import get_retriever, tokenize

SKIP_RELATIONS = {"IN_SECTION", "NEXT", "MEMBER_OF"}   # structural: they connect everything to everything
HUB_DEGREE = 40                                        # do not expand *through* nodes busier than this
MAX_FACTS = 40
MAX_PAGES = 6


@lru_cache(maxsize=1)
def graph():
    return load()


def _label(g, n: str) -> str:
    return g.nodes[n].get("label", n)


# --------------------------------------------------------------------------- seeds
def seeds(question: str, g=None, k_pages: int = 3) -> list[str]:
    g = g or graph()
    q_low = question.lower()
    matched: list[tuple[int, str]] = []
    for n, d in g.nodes(data=True):
        if n.startswith(("page:", "section:", "obj:")):
            continue
        lbl = canon(d.get("label", ""))
        if not lbl or (" " not in lbl and len(lbl) < 4):
            continue
        if re.search(r"(?<![a-z0-9_.])" + re.escape(lbl) + r"(?![a-z0-9_.])", q_low):
            matched.append((-len(lbl), n))
    matched.sort()
    out = [n for _, n in matched]
    for c in get_retriever().search(question, k_pages):
        pid = f"page:{c['slug']}"
        if pid in g:
            out.append(pid)
    return list(dict.fromkeys(out))

# --------------------------------------------------------------------------- expand
def expand(g, start: list[str], hops: int = 2) -> tuple[set[str], list[tuple]]:
    visited = {s for s in start if s in g}
    queue = deque((s, 0) for s in start if s in g)
    seen_edges: set[tuple] = set()
    edges: list[tuple] = []
    while queue:
        cur, dist = queue.popleft()
        if dist >= hops:
            continue
        if dist > 0 and g.degree(cur) > HUB_DEGREE:
            continue
        inc = list(g.out_edges(cur, keys=True, data=True)) + list(g.in_edges(cur, keys=True, data=True))
        for u, v, k, d in inc:
            if d.get("relation") in SKIP_RELATIONS:
                continue
            if (u, v, k) not in seen_edges:
                seen_edges.add((u, v, k))
                edges.append((u, v, d))
            nxt = v if u == cur else u
            if nxt not in visited:
                visited.add(nxt)
                queue.append((nxt, dist + 1))
    return visited, edges

# --------------------------------------------------------------------------- textualize
def _edge_score(d: dict, question_tokens: set[str], g, u, v) -> float:
    """Prefer semantic (llm) edges and edges whose endpoints share words with the question."""
    words = set(tokenize(_label(g, u) + " " + _label(g, v)))
    return {"llm": 3.0, "derived": 1.0}.get(d.get("layer"), 0.5) + len(words & question_tokens)


def textualize(g, question: str, nodes: set[str], edges: list[tuple]) -> tuple[str, list[str]]:
    q_toks = set(tokenize(question))
    kept = [
        (u, v, d) for u, v, d in edges
        if d.get("layer") == "llm" or d.get("relation") in ("RELATED", "LINKS_TO", "MENTIONS")
    ]
    kept.sort(key=lambda e: -_edge_score(e[2], q_toks, g, e[0], e[1]))
    kept = kept[:MAX_FACTS]

    fact_lines = []
    page_hits: dict[str, int] = {}
    for u, v, d in kept:
        src = d.get("source", "")
        if d.get("layer") == "llm" and d.get("evidence"):
            fact_lines.append(f"{_label(g, u)} -[{d['relation']}]-> {_label(g, v)}   [{src}] \"{d['evidence']}\"")
        else:
            fact_lines.append(f"{_label(g, u)} -[{d.get('relation', '')}]-> {_label(g, v)}   [{src}]")
        if src:
            page_hits[src] = page_hits.get(src, 0) + 1
        for end in (u, v):
            if end.startswith("page:"):
                s = end.split(":", 1)[1]
                page_hits[s] = page_hits.get(s, 0) + 1

    reached_slugs = [n.split(":", 1)[1] for n in nodes if n.startswith("page:")]
    reached_slugs.sort(key=lambda s: (-page_hits.get(s, 0), s))
    top_slugs = reached_slugs[:MAX_PAGES]

    ret = get_retriever()
    scores = ret.bm25.scores(tokenize(question))
    passages = []
    for slug in top_slugs:
        best_idx = max((i for i, c in enumerate(ret.chunks) if c["slug"] == slug),
                       key=lambda i: scores[i], default=None)
        if best_idx is not None:
            passages.append(f"[{slug}] {ret.chunks[best_idx]['text']}")

    context = "Facts:\n" + "\n".join(fact_lines) + "\n\nPassages:\n" + "\n\n".join(passages)
    return context, top_slugs

# --------------------------------------------------------------------------- answer
def answer(question: str, hops: int = 2, hybrid: bool = False) -> dict:
    """GraphRAG answer. hybrid=True also appends the flat-RAG top-4 chunks (graph + text)."""
    g = graph()
    start = seeds(question, g)
    nodes, edges = expand(g, start, hops)
    context, pages = textualize(g, question, nodes, edges)
    if hybrid:
        extra = [c for c in get_retriever().search(question, 4) if c["slug"] not in pages]
        context += "\n\n" + "\n\n".join(f"[{c['slug']}] {c['text']}" for c in extra)
        pages += list(dict.fromkeys(c["slug"] for c in extra))
    return {"answer": generate(question, context), "pages": pages, "seeds": start[:10],
            "subgraph": {"nodes": len(nodes), "edges": len(edges)},
            "context_tokens": llm.approx_tokens(context)}


def related(entity: str, g=None) -> list[str]:
    """Every semantic (llm-layer) edge touching an entity, for exploration in class."""
    g = g or graph()
    key = canon(entity)
    nodes = [n for n, d in g.nodes(data=True) if canon(d.get("label", "")) == key]
    out = []
    for n in nodes:
        for u, v, d in list(g.out_edges(n, data=True)) + list(g.in_edges(n, data=True)):
            if d.get("layer") == "llm":
                out.append(f"{_label(g, u)} -[{d['relation']}]-> {_label(g, v)}  [{d['source']}]")
    return sorted(set(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--related")
    ap.add_argument("--hybrid", action="store_true")
    args = ap.parse_args()
    if args.related:
        print("\n".join(related(args.related)) or "(no semantic edges: did you build with the LLM layer?)")
    else:
        q = " ".join(args.question) or "Can I use the 3D view together with map mode?"
        out = answer(q, hybrid=args.hybrid)
        print(out["answer"], "\n\npages:", ", ".join(out["pages"]))
        print("seeds:", out["seeds"], "| subgraph:", out["subgraph"])
