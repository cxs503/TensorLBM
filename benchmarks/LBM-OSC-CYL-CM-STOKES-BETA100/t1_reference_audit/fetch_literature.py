#!/usr/bin/env python3
"""Fetch bibliographic metadata and verbatim quotes for the T1 literature dialogue.

Sources (machine-fetched, no hand transcription):
  * Crossref REST API ``works/{doi}`` for title / authors / journal / pages /
    year / abstract (when deposited).
  * OpenAlex REST API ``works/https://doi.org/{doi}`` as a fallback for the
    abstract (inverted-index reconstruction) when Crossref has none.

Every record is written to ``data/literature_records.json`` with the exact
retrieval URL, timestamp and a boolean recording whether the quote is an
abstract or the title only.  The audit builder reads that JSON (zero hand-copy).

Usage:
    python3 benchmarks/LBM-OSC-CYL-CM-STOKES-BETA100/t1_reference_audit/fetch_literature.py
"""

from __future__ import annotations

import datetime as _dt
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "data" / "literature_records.json"

# Paper list fixed before fetching.  DOI is the machine identifier; the
# historical citation for Stokes (1851) is recorded separately because the
# Crossref DOI is the Cambridge reprint chapter.
PAPERS = [
    {
        "key": "stokes1851",
        "doi": "10.1017/cbo9780511702266.002",
        "historical_citation": (
            "Stokes, G. G. (1851). On the effect of the internal friction of fluids "
            "on the motion of pendulums. Transactions of the Cambridge Philosophical "
            "Society, 9, 8-106."
        ),
        "note": "Crossref DOI resolves to the Cambridge Mathematical and Physical Papers reprint chapter.",
    },
    {"key": "morison1950", "doi": "10.2118/950149-g"},
    {"key": "wang1968", "doi": "10.1017/s0022112068000583"},
    {"key": "honji1981", "doi": "10.1017/s0022112081001894"},
    {"key": "zick1982", "doi": "10.1017/s0022112082000627"},
    {"key": "bearman1985", "doi": "10.1017/s0022112085001562"},
    {"key": "sarpkaya1986", "doi": "10.1017/s0022112086002999"},
    {"key": "ladd1994", "doi": "10.1017/s0022112094001771"},
    {"key": "guo2002", "doi": "10.1103/physreve.65.046308"},
    {"key": "rashid2010", "doi": "10.1007/s10665-010-9395-7"},
]

UA = "tensor-agent/1.0 (mailto:agent@example.org)"


def _get_json(url: str, retries: int = 4) -> dict:
    last: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.load(r)
        except Exception as exc:  # noqa: BLE001 - retry transient API failures
            last = exc
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"GET failed: {url}: {last}")


def _clean(text: str | None) -> str:
    s = re.sub(r"<[^>]+>", "", text or "")
    s = s.replace("&amp;", "&").replace("&#x2212;", "-").replace("&minus;", "-")
    return re.sub(r"\s+", " ", s).strip()


def _openalex_abstract(inv: dict | None) -> str | None:
    if not inv:
        return None
    pos: dict[int, str] = {}
    for word, places in inv.items():
        for p in places:
            pos[p] = word
    return " ".join(pos[i] for i in sorted(pos))


def fetch_one(spec: dict) -> dict:
    doi = spec["doi"]
    cr_url = "https://api.crossref.org/works/" + urllib.parse.quote(doi)
    cr = _get_json(cr_url)["message"]
    authors = []
    for a in cr.get("author", []) or []:
        given = a.get("given") or ""
        family = a.get("family") or a.get("name") or ""
        authors.append((given + " " + family).strip())
    year = None
    for field in ("published-print", "published-online", "published", "issued"):
        parts = (cr.get(field) or {}).get("date-parts")
        if parts and parts[0] and parts[0][0]:
            year = int(parts[0][0])
            break
    abstract = _clean(cr.get("abstract")) or None
    quote_source = "crossref_abstract" if abstract else None
    oa_url = None
    if abstract is None:
        oa_url = (
            "https://api.openalex.org/works/https://doi.org/" + doi + "?mailto=agent@example.org"
        )
        try:
            oa = _get_json(oa_url)
            abstract = _openalex_abstract(oa.get("abstract_inverted_index"))
            if abstract:
                quote_source = "openalex_abstract"
        except Exception:  # noqa: BLE001 - record absence honestly
            pass
    title = _clean((cr.get("title") or [""])[0])
    if not abstract:
        abstract = title
        quote_source = "title_only"
    return {
        "key": spec["key"],
        "doi": doi,
        "crossref_url": cr_url,
        "openalex_url": oa_url,
        "title": title,
        "authors": authors,
        "journal": (cr.get("container-title") or [""])[0],
        "volume": cr.get("volume"),
        "issue": cr.get("issue"),
        "pages": cr.get("page"),
        "year": year,
        "historical_citation": spec.get("historical_citation"),
        "note": spec.get("note"),
        "quote": abstract,
        "quote_source": quote_source,
        "quote_is_abstract": quote_source.endswith("abstract"),
    }


def main() -> int:
    items = []
    for spec in PAPERS:
        rec = fetch_one(spec)
        items.append(rec)
        print(f"[lit] {rec['key']}: {rec['quote_source']} ({len(rec['quote'])} chars)", flush=True)
        time.sleep(1.0)
    payload = {
        "schema": "t1_literature_records/v1",
        "retrieved_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "retrieval": (
            "Crossref REST API works/{doi} for bibliographic fields and deposited "
            "abstracts; OpenAlex works/https://doi.org/{doi} abstract_inverted_index "
            "fallback; HTML tags stripped; no hand transcription."
        ),
        "n_items": len(items),
        "items": items,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {OUT} ({len(items)} items)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
