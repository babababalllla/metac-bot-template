"""Keyless multi-source researcher combining Keenable web search, Google News RSS,
and live Polymarket real-money odds for Metaculus forecasting bots.

Uses only the Python standard library + KeenableSearcher so `uv.lock` stays untouched.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import xml.etree.ElementTree as ET
from typing import Any
from urllib.parse import quote
from urllib.request import Request, urlopen

from integrations.keenable_searcher import KeenableSearcher

logger = logging.getLogger(__name__)

_USER_AGENT = "metac-cross-market-bot/1.0"
_POLYMARKET_SEARCH_URL = (
    "https://gamma-api.polymarket.com/public-search"
    "?q={query}&events_status=active&limit_per_type=6"
)
_GOOGLE_NEWS_RSS_URL = (
    "https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en"
)

_STOPWORDS = frozenset(
    {
        "will",
        "would",
        "could",
        "should",
        "does",
        "do",
        "did",
        "has",
        "have",
        "had",
        "be",
        "been",
        "being",
        "is",
        "are",
        "was",
        "were",
        "the",
        "a",
        "an",
        "of",
        "in",
        "on",
        "at",
        "to",
        "for",
        "by",
        "from",
        "with",
        "about",
        "into",
        "over",
        "after",
        "before",
        "between",
        "during",
        "under",
        "above",
        "or",
        "and",
        "not",
        "than",
        "more",
        "less",
        "least",
        "most",
        "any",
        "what",
        "which",
        "who",
        "whom",
        "when",
        "where",
        "how",
        "many",
        "much",
        "there",
        "this",
        "that",
        "these",
        "those",
        "before",
        "end",
        "year",
        "month",
        "date",
        "reach",
        "exceed",
        "higher",
        "lower",
        "above",
        "below",
        "total",
        "number",
        "percent",
        "percentage",
        "value",
        "price",
        "rate",
        "close",
        "question",
        "metaculus",
        "community",
        "usd",
        "eur",
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
    }
)

_ENTITY_ALIASES = (
    (r"\bfederal\s+reserve\b", "Fed"),
    (r"\bunited\s+states\b", "US"),
    (r"\bartificial\s+intelligence\b", "AI"),
    (r"\binterest\s+rates?\b", "rate"),
)


def extract_search_query(question_text: str, max_terms: int = 8) -> str:
    """Turn a verbose forecasting question into a clean keyword query."""
    cleaned = re.sub(r"https?://\S+", " ", question_text or "")
    cleaned = re.sub(r"[^A-Za-z0-9\s\-./']", " ", cleaned)
    tokens = [t.strip(".-'") for t in cleaned.split()]
    kept: list[str] = []
    seen: set[str] = set()
    for tok in tokens:
        if not tok:
            continue
        low = tok.lower()
        if low in _STOPWORDS:
            continue
        if len(tok) == 1 and not tok.isdigit():
            continue
        if low in seen:
            continue
        seen.add(low)
        kept.append(tok)
        if len(kept) >= max_terms:
            break
    if not kept:
        return (question_text or "").strip()[:120]
    return " ".join(kept)


def _extract_market_queries(question_text: str) -> list[str]:
    """Generate 1-3 short, high-recall queries suitable for Polymarket search."""
    normalized = question_text or ""
    for pat, repl in _ENTITY_ALIASES:
        normalized = re.sub(pat, repl, normalized, flags=re.IGNORECASE)

    # Prefer proper-noun / capitalized entities (short 1-2 word queries have highest recall).
    raw_tokens = re.findall(r"\b[A-Z][A-Za-z0-9\-]{1,}\b", normalized)
    ent_tokens: list[str] = []
    seen: set[str] = set()
    for t in raw_tokens:
        low = t.lower()
        if low in _STOPWORDS or low in seen:
            continue
        seen.add(low)
        ent_tokens.append(t)
        if len(ent_tokens) >= 3:
            break

    q_kw = extract_search_query(normalized, max_terms=3)
    queries: list[str] = []
    if len(ent_tokens) >= 2:
        queries.append(" ".join(ent_tokens[:2]))
    if ent_tokens:
        queries.append(ent_tokens[0])
    if q_kw and q_kw not in queries:
        queries.append(q_kw)
    return queries[:3]


def _parse_json_list(val: Any) -> list[Any]:
    if isinstance(val, list):
        return val
    if isinstance(val, str):
        try:
            parsed = json.loads(val)
            return parsed if isinstance(parsed, list) else []
        except Exception:
            return []
    return []


def _token_overlap_score(query_terms: set[str], candidate_text: str) -> float:
    if not query_terms:
        return 0.0
    cand_terms = {
        t.lower()
        for t in re.findall(r"[A-Za-z0-9]{2,}", candidate_text or "")
        if t.lower() not in _STOPWORDS
    }
    if not cand_terms:
        return 0.0
    hits = query_terms & cand_terms
    return len(hits) / max(1, min(len(query_terms), 5))


def fetch_polymarket_signals(
    question_text: str, timeout_seconds: int = 12, max_events: int = 3
) -> str:
    """Fetch active real-money Polymarket odds relevant to the question."""
    queries = _extract_market_queries(question_text)
    if not queries:
        return ""

    normalized_q = question_text or ""
    for pat, repl in _ENTITY_ALIASES:
        normalized_q = re.sub(pat, repl, normalized_q, flags=re.IGNORECASE)
    query_terms = {
        t.lower()
        for t in extract_search_query(normalized_q, max_terms=10).split()
        if len(t) >= 2
    }
    candidates: dict[str, tuple[float, dict[str, Any]]] = {}

    for q in queries:
        url = _POLYMARKET_SEARCH_URL.format(query=quote(q))
        try:
            req = Request(url, headers={"User-Agent": _USER_AGENT, "Accept": "application/json"})
            with urlopen(req, timeout=timeout_seconds) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            logger.debug("Polymarket search failed for %r: %s", q, exc)
            continue

        for ev in data.get("events") or []:
            ev_id = str(ev.get("id") or ev.get("slug") or "")
            if not ev_id:
                continue
            open_mkts = [m for m in (ev.get("markets") or []) if not m.get("closed")]
            if not open_mkts:
                continue
            ev_title = str(ev.get("title") or "")
            sample_qs = " ".join(str(m.get("question") or "") for m in open_mkts[:4])
            score = _token_overlap_score(query_terms, f"{ev_title} {sample_qs}")
            if score < 0.45:
                continue
            prev = candidates.get(ev_id)
            if prev is None or score > prev[0]:
                candidates[ev_id] = (score, ev)

    if not candidates:
        return ""

    ranked = sorted(
        candidates.values(),
        key=lambda item: (item[0], float(item[1].get("volume24hr") or 0.0)),
        reverse=True,
    )[:max_events]

    lines: list[str] = [
        "Note: Real-money prediction markets are strong external anchors ONLY when resolution criteria and deadlines actually match. Always verify exact date/definition differences."
    ]
    for score, ev in ranked:
        title = ev.get("title") or "Untitled Event"
        vol24 = float(ev.get("volume24hr") or 0.0)
        vol_tot = float(ev.get("volume") or 0.0)
        lines.append(
            f"- Event: {title} (24h vol: ${vol24:,.0f}, total vol: ${vol_tot:,.0f}, match={score:.2f})"
        )
        open_mkts = [m for m in (ev.get("markets") or []) if not m.get("closed")]
        open_mkts.sort(key=lambda m: float(m.get("volumeNum") or m.get("volume") or 0.0), reverse=True)
        for m in open_mkts[:5]:
            mq = m.get("question") or ""
            outcomes = _parse_json_list(m.get("outcomes"))
            prices = _parse_json_list(m.get("outcomePrices"))
            end_date = str(m.get("endDate") or "")[:10]
            pairs = []
            for o, p in zip(outcomes, prices):
                try:
                    pairs.append(f"{o}={float(p) * 100:.1f}%")
                except (TypeError, ValueError):
                    continue
            odds_str = ", ".join(pairs) if pairs else "n/a"
            lines.append(f"    * {mq} -> {odds_str} (end: {end_date or 'n/a'})")

    return "\n".join(lines)


def fetch_google_news_rss(
    question_text: str, timeout_seconds: int = 12, max_items: int = 6
) -> str:
    """Fetch recent news headlines from Google News RSS (keyless)."""
    query = extract_search_query(question_text, max_terms=7)
    if not query:
        return ""
    url = _GOOGLE_NEWS_RSS_URL.format(query=quote(query))
    try:
        req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urlopen(req, timeout=timeout_seconds) as resp:
            xml_bytes = resp.read()
        root = ET.fromstring(xml_bytes)
    except Exception as exc:
        logger.debug("Google News RSS failed for %r: %s", query, exc)
        return ""

    items = root.findall(".//item")[:max_items]
    if not items:
        return ""
    lines = []
    for idx, it in enumerate(items, start=1):
        title = (it.findtext("title") or "").strip()
        pub_date = (it.findtext("pubDate") or "").strip()
        link = (it.findtext("link") or "").strip()
        if title:
            lines.append(f"{idx}. [{pub_date}] {title}\n   {link}")
    return "\n".join(lines)


class CrossMarketResearcher:
    """Keyless research pipeline: Keenable web search + Google News RSS + Polymarket live odds."""

    def __init__(
        self,
        max_web_results: int = 6,
        max_news_items: int = 6,
        timeout_seconds: int = 20,
    ) -> None:
        self.keenable = KeenableSearcher(
            max_results=max_web_results,
            timeout_seconds=timeout_seconds,
        )
        self.max_news_items = max_news_items
        self.timeout_seconds = timeout_seconds

    async def invoke(self, question_text: str) -> str:
        web_task = asyncio.to_thread(self._safe_keenable, question_text)
        news_task = asyncio.to_thread(
            fetch_google_news_rss, question_text, self.timeout_seconds, self.max_news_items
        )
        poly_task = asyncio.to_thread(
            fetch_polymarket_signals, question_text, self.timeout_seconds
        )
        web_res, news_res, poly_res = await asyncio.gather(web_task, news_task, poly_task)

        sections: list[str] = []
        if poly_res:
            sections.append("### Live Prediction Market Signals (Polymarket)\n" + poly_res)
        if web_res:
            sections.append("### Web Search Results (Keenable)\n" + web_res)
        if news_res:
            sections.append("### Recent News Headlines (Google News RSS)\n" + news_res)

        if not sections:
            return "No external search results were retrieved for this question."
        return "\n\n".join(sections)

    def _safe_keenable(self, question_text: str) -> str:
        try:
            query = extract_search_query(question_text, max_terms=10)
            results = self.keenable._search(query)
            if not results:
                return ""
            lines: list[str] = []
            for rank, item in enumerate(results, start=1):
                title = (item.get("title") or item.get("url") or "Untitled").strip()
                url = (item.get("url") or "").strip()
                snippet = (item.get("description") or item.get("snippet") or "").strip()
                if len(snippet) > 700:
                    snippet = snippet[:700].rstrip() + "..."
                lines.append(f"{rank}. {title}\n   {url}\n   {snippet}".rstrip())
            return "\n\n".join(lines)
        except Exception as exc:
            logger.warning("Keenable search failed (falling back to RSS/markets): %s", exc)
        return ""
