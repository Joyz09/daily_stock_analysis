# -*- coding: utf-8 -*-
"""Offline unit tests for lightweight Scrapling + curl_cffi integration."""

from __future__ import annotations

import importlib.util
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import yaml

import src.scrapling_fetcher as scrapling_fetcher
from src.agent.tools.registry import ToolRegistry
from src.agent.tools.search_tools import (
    ALL_SEARCH_TOOLS,
    _handle_fetch_webpage_content,
    fetch_webpage_content_tool,
)
from src.config import Config
from src.search_service import (
    ScraplingFinanceProvider,
    SearchResponse,
    SearchResult,
    SearchService,
    fetch_url_content,
)


def test_no_browser_automation_kernels_imported_or_required():
    """Verify lightweight Scrapling mode uses Selector + curl_cffi without Playwright."""
    assert importlib.util.find_spec("playwright") is None
    assert importlib.util.find_spec("patchright") is None
    assert importlib.util.find_spec("browserforge") is None

    sel = scrapling_fetcher._make_selector("<div><p class='lead'>茅台公告</p></div>")
    assert sel.css("p.lead::text").get() == "茅台公告"


def test_validate_public_url_allows_domains_and_blocks_private_literals():
    """Allow public domain URLs (even if Fake-IP TUN maps DNS) while blocking local literals."""
    assert (
        scrapling_fetcher._validate_public_url("https://np-anotice-stock.eastmoney.com/api/security/ann")
        == "https://np-anotice-stock.eastmoney.com/api/security/ann"
    )
    assert scrapling_fetcher._validate_public_url("http://news.10jqka.com.cn/today_list/")

    for bad_url in (
        "file:///etc/passwd",
        "javascript:alert(1)",
        "http://localhost:8000/secret",
        "http://127.0.0.1/admin",
        "http://192.168.1.10/internal",
        "http://user:pass@finance.eastmoney.com/a/123.html",
    ):
        with pytest.raises(ValueError):
            scrapling_fetcher._validate_public_url(bad_url)


def test_parse_eastmoney_headlines_html():
    """Extract deduplicated headline links and infer date from Eastmoney article URLs."""
    sample_html = """
    <html><body>
      <div class="list">
        <a href="https://finance.eastmoney.com/a/202611281234567.html">央行发布最新流动性调节工具操作公告</a>
        <a href="https://finance.eastmoney.com/a/202611281234567.html">央行发布最新流动性调节工具操作公告</a>
        <a href="//finance.eastmoney.com/a/202611279999999.html">短</a>
        <a href="https://finance.eastmoney.com/a/202611278888888.html">高端制造与白酒龙头最新经营动向追踪</a>
      </div>
    </body></html>
    """
    items = scrapling_fetcher.parse_eastmoney_headlines_html(sample_html, max_results=5)
    assert len(items) == 2
    assert items[0]["url"] == "https://finance.eastmoney.com/a/202611281234567.html"
    assert items[0]["published_date"] == "2026-11-28"
    assert items[1]["url"] == "https://finance.eastmoney.com/a/202611278888888.html"
    assert items[1]["published_date"] == "2026-11-27"


def test_parse_10jqka_headlines_html():
    """Extract 10jqka headline items and convert month-day timestamps cleanly."""
    sample_html = """
    <html><body>
      <div class="list-con">
        <ul>
          <li>
            <span class="arc-title">
              <a href="https://news.10jqka.com.cn/20261128/c67123456.shtml">贵州茅台召开年度战略沟通会回应渠道稳价措施</a>
              <span>11月28日 19:06</span>
            </span>
            <a class="arc-cont">公司表示持续优化直营与经销商协同体系。</a>
          </li>
        </ul>
      </div>
    </body></html>
    """
    items = scrapling_fetcher.parse_10jqka_headlines_html(
        sample_html,
        max_results=5,
        today=date(2026, 11, 28),
    )
    assert len(items) == 1
    assert items[0]["source"] == "同花顺财经"
    assert items[0]["published_date"] == "2026-11-28"
    assert "渠道稳价" in items[0]["title"]
    assert "协同体系" in items[0]["snippet"]


def test_parse_sina_7x24_payload():
    """Parse Sina 7x24 API JSON payload and embedded docurl."""
    payload = {
        "result": {
            "data": {
                "feed": {
                    "list": [
                        {
                            "id": 9001,
                            "rich_text": "【央行：保持流动性合理充裕】央行今日开展逆回购操作。",
                            "create_time": "2026-11-28 19:15:00",
                            "ext": '{"docurl": "https://finance.sina.com.cn/7x24/2026-11-28/doc-123.shtml"}',
                        }
                    ]
                }
            }
        }
    }
    items = scrapling_fetcher.parse_sina_7x24_payload(payload, max_results=5)
    assert len(items) == 1
    assert items[0]["published_date"] == "2026-11-28"
    assert items[0]["url"] == "https://finance.sina.com.cn/7x24/2026-11-28/doc-123.shtml"
    assert items[0]["source"] == "新浪财经7x24"


def test_extract_webpage_content_strips_noise_and_respects_max_chars():
    """Strip nav/script noise inside #ContentBody and enforce max_chars."""
    html_doc = """
    <html>
      <head><title>贵州茅台最新公告解读 - 东方财富网</title></head>
      <body>
        <nav>首页 行情 导航栏</nav>
        <div id="ContentBody">
          <script>window.secretTrack = true;</script>
          <p>贵州茅台今日发布董事会决议公告，明确持续推进稳健分红与产品结构升级。</p>
          <p>机构研报指出公司现金流充裕，核心单品批价表现保持平稳。</p>
        </div>
      </body>
    </html>
    """
    with patch("src.scrapling_fetcher._fetch_raw", return_value=(200, html_doc.encode("utf-8"), html_doc)):
        result = scrapling_fetcher.extract_webpage_content(
            "https://finance.eastmoney.com/a/202611281234567.html",
            max_chars=55,
        )

    assert result["success"] is True
    assert result["engine"] == "scrapling"
    assert "贵州茅台最新公告解读" in result["title"]
    assert "secretTrack" not in result["content"]
    assert "贵州茅台今日发布董事会决议公告" in result["content"]
    assert len(result["content"]) <= 58  # 55 + "..."


def test_fetch_eastmoney_stock_announcements_and_search_aggregation():
    """Aggregate Eastmoney official announcements with matched portal headlines."""
    scrapling_fetcher.clear_portal_cache()
    ann_json = (
        '{"data": {"list": [{"art_code": "AN202611280001", '
        '"title_ch": "贵州茅台第五届董事会2026年度第八次会议决议公告", '
        '"notice_date": "2026-11-28 18:00:00", '
        '"columns": [{"column_name": "董事会决议"}]}]}}'
    )
    headline_item = {
        "title": "贵州茅台系列酒市场调研纪要出炉",
        "snippet": "贵州茅台持续深化渠道改革。",
        "url": "https://finance.eastmoney.com/a/202611280000001.html",
        "source": "东方财富要闻",
        "published_date": "2026-11-28",
    }

    with (
        patch("src.scrapling_fetcher._fetch_raw", return_value=(200, ann_json.encode("utf-8"), ann_json)),
        patch("src.scrapling_fetcher.fetch_eastmoney_headlines", return_value=[headline_item]),
        patch("src.scrapling_fetcher.fetch_10jqka_headlines", return_value=[]),
        patch("src.scrapling_fetcher.fetch_sina_7x24_flash", return_value=[]),
    ):
        results = scrapling_fetcher.search_public_finance_news(
            "贵州茅台 600519",
            stock_code="600519",
            stock_name="贵州茅台",
            max_results=5,
        )

    assert len(results) == 2
    assert results[0]["source"] == "东方财富公告"
    assert "AN202611280001" in results[0]["url"]
    assert results[1]["url"] == headline_item["url"]


def test_config_and_search_service_scrapling_flags(monkeypatch):
    """Default Config disables Scrapling while env true turns SearchService available with zero keys."""
    default_cfg = Config()
    assert default_cfg.scrapling_finance_enabled is False
    assert default_cfg.scrapling_enrich_enabled is False

    monkeypatch.setenv("SCRAPLING_FINANCE_ENABLED", "true")
    monkeypatch.setenv("SCRAPLING_ENRICH_ENABLED", "true")
    loaded_cfg = Config._load_from_env()
    assert loaded_cfg.scrapling_finance_enabled is True
    assert loaded_cfg.scrapling_enrich_enabled is True
    assert loaded_cfg.has_search_capability_enabled() is True

    service = SearchService(
        scrapling_finance_enabled=True,
        scrapling_enrich_enabled=True,
    )
    assert service.is_available is True
    assert any(isinstance(p, ScraplingFinanceProvider) for p in service._providers)
    assert service._constructor_kwargs["scrapling_finance_enabled"] is True
    assert service._constructor_kwargs["scrapling_enrich_enabled"] is True


def test_search_service_news_enrichment_and_announcement_supplement():
    """SearchService retrieves portal news, enriches short snippets, and supplements A-share announcements."""
    today_str = date.today().isoformat()
    service = SearchService(scrapling_finance_enabled=True, scrapling_enrich_enabled=True)

    mock_portal_items = [
        {
            "title": "贵州茅台发布重要经营进展公告",
            "snippet": "贵州茅台公布最新经营情况。",
            "url": "https://data.eastmoney.com/notices/detail/600519/AN001.html",
            "source": "东方财富公告",
            "published_date": today_str,
        }
    ]
    long_article_excerpt = "贵州茅台披露最新分红与产能规划，核心产品销量稳健增长，公司财务现金流充沛，持续强化长期回报机制。"

    with (
        patch("src.scrapling_fetcher.search_public_finance_news", return_value=mock_portal_items),
        patch("src.scrapling_fetcher.fetch_article_text", return_value=long_article_excerpt),
    ):
        resp = service.search_stock_news("600519", "贵州茅台", max_results=3)

    assert resp.success is True
    assert resp.provider == "ScraplingFinance"
    assert len(resp.results) == 1
    assert "持续强化长期回报机制" in resp.results[0].snippet

    with (
        patch("src.scrapling_fetcher.search_public_finance_news", return_value=[]),
        patch("src.scrapling_fetcher.fetch_eastmoney_stock_announcements", return_value=mock_portal_items),
    ):
        intel = service.search_comprehensive_intel("600519", "贵州茅台", max_searches=2)

    assert "announcements" in intel
    assert len(intel["announcements"].results) == 1
    assert intel["announcements"].results[0].source == "东方财富公告"


def test_enrich_respects_disabled_flag():
    """_enrich_response_with_scrapling is a no-op when scrapling_enrich_enabled=False."""
    service = SearchService(scrapling_finance_enabled=True, scrapling_enrich_enabled=False)
    resp = SearchResponse(
        query="test",
        results=[
            SearchResult(
                title="短标题新闻",
                snippet="短摘要",
                url="https://finance.eastmoney.com/a/202611281234567.html",
                source="东方财富",
            )
        ],
        provider="ScraplingFinance",
        success=True,
    )
    with patch("src.scrapling_fetcher.fetch_article_text") as mocked_fetch:
        service._enrich_response_with_scrapling(resp)
    mocked_fetch.assert_not_called()
    assert resp.results[0].snippet == "短摘要"


def test_fetch_url_content_prefers_scrapling_with_newspaper_fallback():
    """fetch_url_content uses Scrapling text when sufficient and falls back to newspaper3k on failure."""
    long_text = "这是一段通过 Scrapling Selector 提取的完整财经报道正文内容，确保长度超过四十个字符以便优先返回。"
    with patch("src.scrapling_fetcher.fetch_article_text", return_value=long_text):
        assert fetch_url_content("https://finance.eastmoney.com/a/202611281234567.html") == long_text

    fake_article = SimpleNamespace(text="第一段正文。\n\n第二段正文。", download=lambda: None, parse=lambda: None)
    with (
        patch("src.scrapling_fetcher.fetch_article_text", side_effect=RuntimeError("boom")),
        patch("src.search_service.Article", return_value=fake_article),
    ):
        assert fetch_url_content("https://finance.eastmoney.com/a/202611281234567.html") == "第一段正文。\n第二段正文。"


def test_agent_fetch_webpage_tool_registered_and_policy_valid():
    """fetch_webpage_content registers cleanly in ALL_SEARCH_TOOLS and passes strict policy validation."""
    assert fetch_webpage_content_tool in ALL_SEARCH_TOOLS
    registry = ToolRegistry()
    for tool_def in ALL_SEARCH_TOOLS:
        registry.register(tool_def)
    registry.validate_tool_policies(strict=True)
    assert registry.get("fetch_webpage_content") is fetch_webpage_content_tool

    with patch(
        "src.scrapling_fetcher.extract_webpage_content",
        return_value={"success": True, "url": "https://finance.eastmoney.com/a/1.html", "content": "正文"},
    ) as mocked_extract:
        out = _handle_fetch_webpage_content("https://finance.eastmoney.com/a/1.html", max_chars=99999)

    assert out["success"] is True
    mocked_extract.assert_called_once_with("https://finance.eastmoney.com/a/1.html", max_chars=5000)


def test_custom_workflow_yaml_if_present():
    """Validate syntax of .github/workflows/desktop-custom-build.yml if created."""
    wf_path = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "desktop-custom-build.yml"
    if wf_path.exists():
        data = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
        assert isinstance(data, dict)
        assert "jobs" in data
