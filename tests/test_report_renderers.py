"""报告渲染器（HTML/PDF）测试。"""

from __future__ import annotations

import sys
import tempfile

from sinopulse.engines.report.renderers.html_renderer import render_html
from sinopulse.engines.report.renderers.pdf_renderer import render_pdf


def test_render_html_writes_file() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        result = render_html(
            title="测试 HTML 报告",
            event_id=1,
            abstract="摘要内容",
            sections=[{"title": "章节一", "markdown": "## 子标题\n\n- 条目1", "order": 1}],
            metadata={"run_mode": "standard"},
            output_dir=tmpdir,
            plotly_payload={"sentiment": {"labels": ["positive"], "values": [1]}},
            citation_entries=["张三 [weibo]. (2026, 04 06). 引用内容 [Social media post]."],
        )
        assert result.file_path is not None
        assert result.file_path.exists()
        html = result.file_path.read_text(encoding="utf-8")
        assert "测试 HTML 报告" in html
        assert "目录" in html
        assert "参考文献" in html


def test_render_pdf_skipped_when_no_output_dir() -> None:
    result = render_pdf(
        html_content="<html><body>test</body></html>",
        event_id=1,
        output_dir=None,
    )
    assert result.status == "skipped"
    assert result.file_path is None


def test_render_pdf_skipped_when_weasyprint_unavailable(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "weasyprint", None)
    result = render_pdf(
        html_content="<html><body>test</body></html>",
        event_id=1,
        output_dir=tempfile.gettempdir(),
    )
    assert result.status in {"skipped", "failed"}
