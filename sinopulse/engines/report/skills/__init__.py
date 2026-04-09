"""Report Engine skills."""

from sinopulse.engines.report.skills.claim_extractor import ExtractedClaim, extract_claims
from sinopulse.engines.report.skills.fact_compiler import FactCompiler, SectionFacts
from sinopulse.engines.report.skills.report_verifier import (
    ReportVerifier,
    VerificationIssue,
    VerificationResult,
)
from sinopulse.engines.report.skills.report_benchmark import (
    BenchmarkResult,
    ReportBenchmark,
)
from sinopulse.engines.report.skills.platform_comparability import (
    PlatformCrawlMetrics,
    compute_platform_crawl_metrics,
    generate_comparability_note,
    persist_platform_crawl_metrics,
    serialize_platform_metrics,
)
from sinopulse.engines.report.skills.citation_formatter import (
    CitationEntry,
    build_citation_entries,
    format_social_media_citation,
    normalize_citation_style,
    render_citations_markdown,
    render_citations_plain,
)

__all__ = [
    "ExtractedClaim",
    "extract_claims",
    "FactCompiler",
    "SectionFacts",
    "ReportVerifier",
    "VerificationIssue",
    "VerificationResult",
    "BenchmarkResult",
    "ReportBenchmark",
    "PlatformCrawlMetrics",
    "compute_platform_crawl_metrics",
    "generate_comparability_note",
    "persist_platform_crawl_metrics",
    "serialize_platform_metrics",
    "CitationEntry",
    "build_citation_entries",
    "format_social_media_citation",
    "normalize_citation_style",
    "render_citations_markdown",
    "render_citations_plain",
]
