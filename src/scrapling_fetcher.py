# -*- coding: utf-8 -*-
"""Lightweight Scrapling Selector + curl_cffi HTTP fetcher for compliant portals.

Uses ``curl_cffi.requests`` (pure HTTP/TLS Chrome impersonation) and
``scrapling.parser.Selector`` without Playwright/Patchright browser kernels.
All runtime logger messages remain strictly English to comply with
``scripts/check_english_logs.py``.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import re
import threading
import time
from datetime import date, datetime
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urljoin, urlparse

import requests
from lxml import html as lxml_html

logger = logging.getLogger(__name__)

_DEFAULT_TIMEOUT = 8
_CACHE_TTL_SECONDS = 300
_IGNORED_HTML_TAGS = ("script", "style", "noscript", "nav", "footer", "header", "aside", "iframe")
_ARTICLE_CONTAINER_SELECTORS = (
    "#ContentBody",
    ".txtinfos",
    ".main-text",
    ".atc-content",
    "article",
    "main",
    '[role="main"]',
    ".article-content",
    ".news-content",
    ".post-content",
)
_GENERIC_STOP_WORDS = frozenset(
    {
        "股票",
        "最新消息",
        "最新",
        "新闻",
        "重大",
        "事件",
        "公告",
        "重要公告",
        "公司公告",
        "上交所",
        "深交所",
        "cninfo",
        "stock",
        "latest",
        "news",
        "events",
        "report",
        "analysis",
        "a股",
        "港股",
        "美股",
    }
)

_portal_cache_lock = threading.RLock()
_portal_cache: Dict[str, Tuple[float, List[Dict[str, Any]]]] = {}


def clear_portal_cache() -> None:
    """Clear in-memory portal headline cache (primarily for tests)."""
    with _portal_cache_lock:
        _portal_cache.clear()


def _get_cached_portal_items(key: str) -> Optional[List[Dict[str, Any]]]:
    with _portal_cache_lock:
        entry = _portal_cache.get(key)
        if entry is None:
            return None
        ts, items = entry
        if time.monotonic() - ts > _CACHE_TTL_SECONDS:
            _portal_cache.pop(key, None)
            return None
        return [dict(item) for item in items]


def _set_cached_portal_items(key: str, items: List[Dict[str, Any]]) -> None:
    with _portal_cache_lock:
        _portal_cache[key] = (time.monotonic(), [dict(item) for item in items])


def _validate_public_url(url: str) -> str:
    """Validate that *url* is a public HTTP/HTTPS URL without embedded creds or local IPs."""
    cleaned = str(url or "").strip()
    if not cleaned:
        raise ValueError("URL must not be empty")

    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in ("http", "https"):
        raise ValueError(f"Unsupported URL scheme: {parsed.scheme or '<empty>'}")

    if parsed.username or parsed.password:
        raise ValueError("URL must not contain embedded credentials")

    hostname = (parsed.hostname or "").strip().lower().rstrip(".")
    if not hostname:
        raise ValueError("URL hostname is missing")

    if hostname == "localhost" or hostname.endswith(".local") or hostname.endswith(".localhost"):
        raise ValueError(f"Local hostname is blocked: {hostname}")

    try:
        ip_obj = ipaddress.ip_address(hostname)
    except ValueError:
        ip_obj = None

    if ip_obj is not None and (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_unspecified
        or ip_obj.is_multicast
    ):
        raise ValueError(f"Private or local IP address is blocked: {hostname}")

    return cleaned


def _detect_html_charset(raw_bytes: bytes, content_type: str = "") -> Optional[str]:
    """Detect declared charset from HTTP Content-Type or HTML meta tags."""
    if content_type:
        m = re.search(r"charset\s*=\s*['\"]?([a-zA-Z0-9._-]+)", content_type, re.IGNORECASE)
        if m:
            return m.group(1).strip().lower()

    head_ascii = raw_bytes[:2048].decode("ascii", errors="ignore")
    m = re.search(r"<meta[^>]+charset\s*=\s*['\"]?([a-zA-Z0-9._-]+)", head_ascii, re.IGNORECASE)
    if m:
        return m.group(1).strip().lower()
    return None


def _decode_bytes(raw_bytes: bytes, *, encoding: Optional[str] = None, content_type: str = "") -> str:
    """Decode response bytes with explicit/declared charset and Chinese encoding fallbacks."""
    if not raw_bytes:
        return ""

    candidates: List[str] = []
    if encoding:
        candidates.append(encoding)
    declared = _detect_html_charset(raw_bytes, content_type)
    if declared:
        normalized = "gb18030" if declared in ("gbk", "gb2312", "gb18030") else declared
        if normalized not in candidates:
            candidates.append(normalized)
    for fallback in ("utf-8", "gb18030"):
        if fallback not in candidates:
            candidates.append(fallback)

    for codec in candidates:
        try:
            return raw_bytes.decode(codec)
        except (LookupError, UnicodeDecodeError):
            continue

    return raw_bytes.decode("utf-8", errors="replace")


def _get_curl_cffi_requests():
    """Import curl_cffi.requests lazily for lightweight Chrome TLS impersonation."""
    import curl_cffi.requests as curl_requests
    return curl_requests


def _make_selector(html_text: str):
    """Build a Scrapling Selector from HTML text."""
    from scrapling.parser import Selector
    return Selector(html_text)


def _fetch_raw(
    url: str,
    *,
    timeout: int = _DEFAULT_TIMEOUT,
    headers: Optional[Dict[str, str]] = None,
    encoding: Optional[str] = None,
) -> Tuple[int, bytes, str]:
    """Fetch a public HTTP/HTTPS URL via curl_cffi with requests fallback."""
    validated_url = _validate_public_url(url)
    req_headers = {
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,application/json;q=0.8,*/*;q=0.7",
        "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
        **(headers or {}),
    }

    try:
        curl_requests = _get_curl_cffi_requests()
        resp = curl_requests.get(
            validated_url,
            impersonate="chrome",
            timeout=timeout,
            allow_redirects=True,
            headers=req_headers,
        )
        status = int(getattr(resp, "status_code", getattr(resp, "status", 200)) or 200)
        body = getattr(resp, "content", None)
        if body is None:
            body = getattr(resp, "body", b"")
        if isinstance(body, str):
            raw_bytes = body.encode("utf-8", errors="replace")
            decoded = body
            return status, raw_bytes, decoded
        raw_bytes = bytes(body or b"")
        resp_headers = getattr(resp, "headers", None) or {}
        content_type = str(resp_headers.get("content-type") or resp_headers.get("Content-Type") or "")
        return status, raw_bytes, _decode_bytes(raw_bytes, encoding=encoding, content_type=content_type)
    except ImportError as exc:
        logger.debug("curl_cffi unavailable, falling back to requests: %s", exc)
    except Exception as exc:
        logger.debug("curl_cffi request failed for %s: %s", validated_url, exc)
        raise

    fallback_headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        ),
        **req_headers,
    }
    r = requests.get(validated_url, timeout=timeout, headers=fallback_headers)
    r.raise_for_status()
    raw_bytes = r.content or b""
    content_type = str(r.headers.get("content-type") or "")
    return int(r.status_code), raw_bytes, _decode_bytes(raw_bytes, encoding=encoding, content_type=content_type)


def _clean_html_element_text(fragment_html: str) -> str:
    """Strip noisy tags from an HTML fragment and normalize paragraph whitespace."""
    if not fragment_html:
        return ""
    try:
        tree = lxml_html.fromstring(fragment_html)
        for tag_name in _IGNORED_HTML_TAGS:
            for el in tree.xpath(f".//{tag_name}"):
                el.drop_tree()
        raw_text = tree.text_content()
    except Exception:
        raw_text = re.sub(r"<[^>]+>", " ", fragment_html)

    lines = [re.sub(r"[ \t\r\f\v]+", " ", line).strip() for line in raw_text.splitlines()]
    non_empty = [line for line in lines if line]
    return "\n".join(non_empty)


def extract_webpage_content(
    url: str,
    *,
    timeout: int = _DEFAULT_TIMEOUT,
    max_chars: int = 2000,
) -> Dict[str, Any]:
    """Fetch a public webpage and extract its clean title and main article text."""
    try:
        status, _raw, html_text = _fetch_raw(url, timeout=timeout)
        if status >= 400:
            raise RuntimeError(f"HTTP {status}")

        selector = _make_selector(html_text)
        title_parts = selector.css("title::text").getall()
        title = " ".join(part.strip() for part in title_parts if part and part.strip()).strip()

        extracted = ""
        for container_css in _ARTICLE_CONTAINER_SELECTORS:
            nodes = selector.css(container_css)
            if not nodes:
                continue
            combined = "\n".join(
                _clean_html_element_text(str(getattr(node, "html_content", "") or ""))
                for node in nodes
            ).strip()
            if len(combined) >= 40:
                extracted = combined
                break

        if len(extracted) < 40:
            p_nodes = selector.css("p")
            if p_nodes:
                p_text = "\n".join(
                    _clean_html_element_text(str(getattr(node, "html_content", "") or ""))
                    for node in p_nodes
                ).strip()
                if len(p_text) > len(extracted):
                    extracted = p_text

        if not extracted:
            body_nodes = selector.css("body")
            if body_nodes:
                extracted = _clean_html_element_text(str(getattr(body_nodes[0], "html_content", "") or ""))
            else:
                extracted = _clean_html_element_text(html_text)

        if max_chars > 0 and len(extracted) > max_chars:
            extracted = extracted[:max_chars].rstrip() + "..."

        return {
            "success": True,
            "url": url,
            "title": title,
            "content": extracted,
            "engine": "scrapling",
            "error": None,
        }
    except Exception as exc:
        logger.debug("Webpage extraction failed for %s: %s", url, exc)
        return {
            "success": False,
            "url": url,
            "title": "",
            "content": "",
            "engine": "scrapling",
            "error": str(exc),
        }


def fetch_article_text(url: str, *, timeout: int = 5, max_chars: int = 1500) -> str:
    """Convenience helper returning extracted article text or empty string on error."""
    result = extract_webpage_content(url, timeout=timeout, max_chars=max_chars)
    if result.get("success"):
        return str(result.get("content") or "")
    return ""


def _extract_a_share_code(stock_code: str, query: str = "") -> str:
    """Extract canonical 6-digit A-share ticker from stock_code or query."""
    pattern = re.compile(
        r"(?:^|[^0-9])(?:(?:SH|SZ|BJ)\.?)?((?:00|30|60|68|83|87|43|92)\d{4})(?:\.(?:SH|SZ|BJ))?(?:[^0-9]|$)",
        re.IGNORECASE,
    )
    for candidate in (stock_code, query):
        text = str(candidate or "").strip()
        if not text:
            continue
        match = pattern.search(text)
        if match:
            return match.group(1)
    return ""


def _parse_eastmoney_date_from_url(url: str) -> Optional[str]:
    match = re.search(r"/a/(20\d{2})(\d{2})(\d{2})\d+\.html", url)
    if not match:
        return None
    return f"{match.group(1)}-{match.group(2)}-{match.group(3)}"


def _parse_10jqka_date(raw_date: str, today: Optional[date] = None) -> Optional[str]:
    text = str(raw_date or "").strip()
    match = re.search(r"(\d{1,2})月(\d{1,2})日", text)
    if not match:
        return None
    month = int(match.group(1))
    day = int(match.group(2))
    ref_today = today or datetime.now().date()
    year = ref_today.year
    if month > ref_today.month + 1:
        year -= 1
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return None


def fetch_eastmoney_stock_announcements(
    stock_code: str,
    *,
    max_results: int = 5,
    timeout: int = _DEFAULT_TIMEOUT,
) -> List[Dict[str, Any]]:
    """Fetch latest A-share company announcements from Eastmoney public notice API."""
    code = _extract_a_share_code(stock_code)
    if not code:
        return []

    limit = max(1, min(int(max_results), 20))
    url = (
        "https://np-anotice-stock.eastmoney.com/api/security/ann"
        f"?sr=-1&page_size={limit}&page_index=1&ann_type=A&stock_list={code}&f_node=0&s_node=0"
    )
    try:
        status, _raw, body_text = _fetch_raw(url, timeout=timeout)
        if status >= 400:
            raise RuntimeError(f"HTTP {status}")
        payload = json.loads(body_text)
        items = ((payload.get("data") or {}).get("list")) or []
        results: List[Dict[str, Any]] = []
        for entry in items[:limit]:
            art_code = str(entry.get("art_code") or "").strip()
            title = str(entry.get("title_ch") or entry.get("title") or "").strip()
            if not title:
                continue
            notice_date = str(entry.get("notice_date") or entry.get("display_time") or "").strip()
            pub_date = notice_date[:10] if len(notice_date) >= 10 else None
            columns = [
                str(col.get("column_name") or "").strip()
                for col in (entry.get("columns") or [])
                if isinstance(col, dict) and str(col.get("column_name") or "").strip()
            ]
            col_prefix = f"[{'/'.join(columns)}] " if columns else ""
            detail_url = (
                f"https://data.eastmoney.com/notices/detail/{code}/{art_code}.html"
                if art_code
                else f"https://data.eastmoney.com/notices/stock/{code}.html"
            )
            results.append(
                {
                    "title": title,
                    "snippet": f"{col_prefix}{title}"[:350],
                    "url": detail_url,
                    "source": "东方财富公告",
                    "published_date": pub_date,
                }
            )
        return results
    except Exception as exc:
        logger.debug("Eastmoney announcement fetch failed for %s: %s", code, exc)
        return []


def parse_eastmoney_headlines_html(html_text: str, *, max_results: int = 12) -> List[Dict[str, Any]]:
    """Parse Eastmoney finance headlines HTML via Scrapling Selector."""
    selector = _make_selector(html_text)
    seen_urls = set()
    seen_titles = set()
    results: List[Dict[str, Any]] = []

    for node in selector.css('a[href*="finance.eastmoney.com/a/"]'):
        href = str(node.attrib.get("href") or "").strip()
        if not href:
            continue
        abs_url = urljoin("https://finance.eastmoney.com/", href)
        if not re.search(r"/a/\d+\.html$", abs_url):
            continue
        title = re.sub(r"\s+", " ", " ".join(node.css("::text").getall())).strip()
        if len(title) < 8:
            continue
        if abs_url in seen_urls or title in seen_titles:
            continue
        seen_urls.add(abs_url)
        seen_titles.add(title)
        results.append(
            {
                "title": title,
                "snippet": title,
                "url": abs_url,
                "source": "东方财富要闻",
                "published_date": _parse_eastmoney_date_from_url(abs_url),
            }
        )
        if len(results) >= max_results:
            break
    return results


def fetch_eastmoney_headlines(
    *,
    max_results: int = 12,
    timeout: int = _DEFAULT_TIMEOUT,
) -> List[Dict[str, Any]]:
    """Fetch public financial headlines from Eastmoney with TTL cache."""
    cached = _get_cached_portal_items("eastmoney_headlines")
    if cached is not None:
        return cached[:max_results]

    url = "https://finance.eastmoney.com/a/ccjdd.html"
    try:
        status, _raw, html_text = _fetch_raw(url, timeout=timeout)
        if status >= 400:
            raise RuntimeError(f"HTTP {status}")
        items = parse_eastmoney_headlines_html(html_text, max_results=max(20, max_results))
        if items:
            _set_cached_portal_items("eastmoney_headlines", items)
        return items[:max_results]
    except Exception as exc:
        logger.debug("Eastmoney headlines fetch failed: %s", exc)
        return []


def parse_10jqka_headlines_html(
    html_text: str,
    *,
    max_results: int = 12,
    today: Optional[date] = None,
) -> List[Dict[str, Any]]:
    """Parse 10jqka finance today_list HTML via Scrapling Selector."""
    selector = _make_selector(html_text)
    seen_urls = set()
    results: List[Dict[str, Any]] = []

    for li in selector.css(".list-con ul li"):
        title_links = li.css(".arc-title a")
        if not title_links:
            continue
        link_el = title_links[0]
        href = str(link_el.attrib.get("href") or "").strip()
        if not href:
            continue
        abs_url = urljoin("https://news.10jqka.com.cn/", href)
        if abs_url in seen_urls:
            continue

        title = str(link_el.attrib.get("title") or "").strip()
        if not title:
            title = re.sub(r"\s+", " ", " ".join(link_el.css("::text").getall())).strip()
        if len(title) < 6:
            continue

        raw_date = " ".join(li.css(".arc-title span::text").getall()).strip()
        pub_date = _parse_10jqka_date(raw_date, today=today)
        snippet = re.sub(r"\s+", " ", " ".join(li.css("a.arc-cont::text").getall())).strip() or title

        seen_urls.add(abs_url)
        results.append(
            {
                "title": title,
                "snippet": snippet[:350],
                "url": abs_url,
                "source": "同花顺财经",
                "published_date": pub_date,
            }
        )
        if len(results) >= max_results:
            break
    return results


def fetch_10jqka_headlines(
    *,
    max_results: int = 12,
    timeout: int = _DEFAULT_TIMEOUT,
) -> List[Dict[str, Any]]:
    """Fetch public financial headlines from 10jqka with GB18030 decoding and TTL cache."""
    cached = _get_cached_portal_items("10jqka_headlines")
    if cached is not None:
        return cached[:max_results]

    url = "https://news.10jqka.com.cn/today_list/"
    try:
        status, _raw, html_text = _fetch_raw(url, timeout=timeout, encoding="gb18030")
        if status >= 400:
            raise RuntimeError(f"HTTP {status}")
        items = parse_10jqka_headlines_html(html_text, max_results=max(20, max_results))
        if items:
            _set_cached_portal_items("10jqka_headlines", items)
        return items[:max_results]
    except Exception as exc:
        logger.debug("10jqka headlines fetch failed: %s", exc)
        return []


def parse_sina_7x24_payload(payload: Dict[str, Any], *, max_results: int = 15) -> List[Dict[str, Any]]:
    """Parse Sina 7x24 live feed JSON payload into normalized news entries."""
    feed_list = ((((payload.get("result") or {}).get("data") or {}).get("feed") or {}).get("list")) or []
    results: List[Dict[str, Any]] = []
    for entry in feed_list[:max_results]:
        rich_text = re.sub(r"<[^>]+>", "", str(entry.get("rich_text") or "")).strip()
        rich_text = re.sub(r"\s+", " ", rich_text)
        if not rich_text:
            continue

        bracket_match = re.match(r"^【([^】]{4,80})】(.*)$", rich_text)
        if bracket_match:
            title = bracket_match.group(1).strip()
            body = bracket_match.group(2).strip() or rich_text
        else:
            title = rich_text[:60].rstrip() + ("..." if len(rich_text) > 60 else "")
            body = rich_text

        create_time = str(entry.get("create_time") or "").strip()
        pub_date = create_time[:10] if len(create_time) >= 10 else None

        docurl = str(entry.get("docurl") or "").strip()
        if not docurl and isinstance(entry.get("ext"), str) and entry["ext"].strip():
            try:
                ext_data = json.loads(entry["ext"])
                if isinstance(ext_data, dict):
                    docurl = str(ext_data.get("docurl") or "").strip()
            except ValueError:
                pass
        if not docurl:
            docurl = "https://finance.sina.com.cn/7x24/"

        results.append(
            {
                "title": title,
                "snippet": body[:350],
                "url": docurl,
                "source": "新浪财经7x24",
                "published_date": pub_date,
            }
        )
    return results


def fetch_sina_7x24_flash(
    *,
    max_results: int = 15,
    timeout: int = _DEFAULT_TIMEOUT,
) -> List[Dict[str, Any]]:
    """Fetch Sina Finance 7x24 real-time flash news with TTL cache."""
    cached = _get_cached_portal_items("sina_7x24")
    if cached is not None:
        return cached[:max_results]

    limit = max(1, min(int(max_results), 30))
    url = f"https://zhibo.sina.com.cn/api/zhibo/feed?page=1&page_size={max(15, limit)}&zhibo_id=152"
    try:
        status, _raw, body_text = _fetch_raw(url, timeout=timeout)
        if status >= 400:
            raise RuntimeError(f"HTTP {status}")
        payload = json.loads(body_text)
        items = parse_sina_7x24_payload(payload, max_results=max(15, limit))
        if items:
            _set_cached_portal_items("sina_7x24", items)
        return items[:max_results]
    except Exception as exc:
        logger.debug("Sina 7x24 fetch failed: %s", exc)
        return []


def _extract_match_keywords(query: str, stock_code: str, stock_name: str) -> List[str]:
    """Build clean keywords for filtering portal headlines against the target stock/query."""
    keywords: List[str] = []
    seen = set()

    def _add(term: str) -> None:
        cleaned = str(term or "").strip()
        lowered = cleaned.lower()
        if not cleaned or len(cleaned) < 2 or lowered in _GENERIC_STOP_WORDS or lowered in seen:
            return
        seen.add(lowered)
        keywords.append(cleaned)

    _add(stock_name)
    a_code = _extract_a_share_code(stock_code, query)
    if a_code:
        _add(a_code)
    if stock_code:
        bare = re.sub(r"\.(SH|SZ|BJ|HK|US)$", "", str(stock_code).strip(), flags=re.IGNORECASE)
        _add(bare)

    for token in re.split(r"[\s,，、()（）/|]+", str(query or "")):
        _add(token)

    return keywords


def _dedupe_portal_items(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen_urls = set()
    seen_titles = set()
    deduped: List[Dict[str, Any]] = []
    for item in items:
        url = str(item.get("url") or "").strip()
        title = str(item.get("title") or "").strip()
        if not title:
            continue
        url_key = url.rstrip("/").lower() if url else ""
        title_key = re.sub(r"\s+", "", title).lower()
        if (url_key and url_key in seen_urls) or title_key in seen_titles:
            continue
        if url_key:
            seen_urls.add(url_key)
        seen_titles.add(title_key)
        deduped.append(item)
    return deduped


def search_public_finance_news(
    query: str,
    *,
    stock_code: str = "",
    stock_name: str = "",
    max_results: int = 5,
    days: int = 7,
    timeout: int = _DEFAULT_TIMEOUT,
) -> List[Dict[str, Any]]:
    """Aggregate public Eastmoney, 10jqka, and Sina 7x24 items for a stock or market query."""
    del days  # Window filtering is handled downstream by SearchService._filter_news_response
    limit = max(1, int(max_results))
    combined: List[Dict[str, Any]] = []

    a_code = _extract_a_share_code(stock_code, query)
    if a_code:
        combined.extend(
            fetch_eastmoney_stock_announcements(a_code, max_results=limit, timeout=timeout)
        )

    portal_items: List[Dict[str, Any]] = []
    for fetcher_fn in (fetch_eastmoney_headlines, fetch_10jqka_headlines, fetch_sina_7x24_flash):
        try:
            portal_items.extend(fetcher_fn(max_results=15, timeout=timeout))
        except Exception as exc:
            logger.debug("Portal fetcher failed: %s", exc)

    keywords = _extract_match_keywords(query, stock_code, stock_name)
    is_broad_query = not str(stock_code or "").strip() and not str(stock_name or "").strip()

    if keywords:
        scored: List[Tuple[int, Dict[str, Any]]] = []
        for item in portal_items:
            haystack = f"{item.get('title', '')} {item.get('snippet', '')}".lower()
            hits = sum(1 for kw in keywords if kw.lower() in haystack)
            if hits > 0:
                scored.append((hits, item))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        combined.extend(item for _score, item in scored)

    if is_broad_query and len(combined) < limit:
        combined.extend(portal_items)

    return _dedupe_portal_items(combined)[:limit]
