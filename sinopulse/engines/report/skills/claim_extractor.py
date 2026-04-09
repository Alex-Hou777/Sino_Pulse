"""Claim Extractor — 从生成的报告文本中提取 claim 及其引用。

在 Section Writer 生成文本后运行，提取每个句级声明的：
1. 定量声明（含数字的句子）
2. 引用的 record_id
3. 平台名称提及
4. 方法论声明

输出用于校验层核验。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_CITE_RE = re.compile(r"\[数据来源:\s*post_(\d+)\]")
_NUMBER_RE = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?[%％]?")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?；;])")
_METHODOLOGY_KEYWORDS_STRONG = (
    "seed",
    "temperature",
    "krippendorff",
    "cohen",
    "prompt版本",
    "信度",
)
_METHODOLOGY_KEYWORDS_WEAK = (
    "methodology",
    "方法论",
    "分析方法",
    "标注方法",
    "模型",
    "prompt",
    "采样",
    "聚类",
    "去重",
    "过滤",
    "llm",
    "编码",
)
_PLATFORM_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("weibo", re.compile(r"微博|weibo|\bwb\b", re.IGNORECASE)),
    ("bilibili", re.compile(r"B站|哔哩哔哩|bilibili|\bbili\b", re.IGNORECASE)),
    ("zhihu", re.compile(r"知乎|zhihu", re.IGNORECASE)),
    ("douyin", re.compile(r"抖音|douyin|\bdy\b", re.IGNORECASE)),
    ("xiaohongshu", re.compile(r"小红书|xiaohongshu|rednote|\bxhs\b", re.IGNORECASE)),
    ("kuaishou", re.compile(r"快手|kuaishou|\bks\b", re.IGNORECASE)),
    ("tieba", re.compile(r"贴吧|tieba", re.IGNORECASE)),
)


@dataclass
class ExtractedClaim:
    """从报告文本中提取的单个声明。"""

    text: str
    claim_type: str
    numbers: list[str] = field(default_factory=list)
    cited_record_ids: list[int] = field(default_factory=list)
    mentioned_platforms: list[str] = field(default_factory=list)
    section_id: str = ""


def extract_claims(report_text: str, section_id: str) -> list[ExtractedClaim]:
    """从报告文本中提取全部 claim（确定性正则解析，不调用 LLM）。"""
    claims: list[ExtractedClaim] = []
    for sentence in _iter_candidate_sentences(report_text):
        if sentence.startswith("[数据来源:") and claims:
            extra_ids = _extract_cited_record_ids(sentence)
            for rid in extra_ids:
                if rid not in claims[-1].cited_record_ids:
                    claims[-1].cited_record_ids.append(rid)
            continue

        cited_record_ids = _extract_cited_record_ids(sentence)
        numbers = _extract_numbers(sentence)
        platforms = _extract_platforms(sentence)
        claim_type = _resolve_claim_type(sentence, numbers, platforms)

        claims.append(
            ExtractedClaim(
                text=sentence,
                claim_type=claim_type,
                numbers=numbers,
                cited_record_ids=cited_record_ids,
                mentioned_platforms=platforms,
                section_id=section_id,
            )
        )
    return claims


def _iter_candidate_sentences(report_text: str) -> list[str]:
    """从 Markdown 文本中抽取可校验句子。"""
    text = str(report_text or "").replace("\r\n", "\n")
    lines = text.split("\n")

    candidates: list[str] = []
    in_code_block = False
    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("```"):
            in_code_block = not in_code_block
            continue
        if in_code_block:
            continue
        if line.startswith("#") or line.startswith(">"):
            continue

        parts = _SENTENCE_SPLIT_RE.split(line)
        for part in parts:
            sentence = part.strip()
            if not sentence:
                continue
            if sentence in {"-", "*", "|"}:
                continue
            candidates.append(sentence)
    return candidates


def _extract_cited_record_ids(sentence: str) -> list[int]:
    ids: list[int] = []
    seen: set[int] = set()
    for match in _CITE_RE.finditer(sentence):
        rid = int(match.group(1))
        if rid in seen:
            continue
        seen.add(rid)
        ids.append(rid)
    return ids


def _extract_numbers(sentence: str) -> list[str]:
    values: list[str] = []
    seen: set[str] = set()
    for match in _NUMBER_RE.finditer(sentence):
        token = str(match.group(0)).strip()
        if not token or token in seen:
            continue
        seen.add(token)
        values.append(token)
    return values


def _extract_platforms(sentence: str) -> list[str]:
    platforms: list[str] = []
    seen: set[str] = set()
    for canonical, pattern in _PLATFORM_PATTERNS:
        if not pattern.search(sentence):
            continue
        if canonical in seen:
            continue
        seen.add(canonical)
        platforms.append(canonical)
    return platforms


def _resolve_claim_type(sentence: str, numbers: list[str], platforms: list[str]) -> str:
    lowered = sentence.lower()
    # 强关键词：一定是方法论声明
    if any(keyword in lowered for keyword in _METHODOLOGY_KEYWORDS_STRONG):
        return "methodology"
    # 弱关键词：仅在无数值时判定为方法论（避免含数据的内容句被误分类）
    if any(keyword in lowered for keyword in _METHODOLOGY_KEYWORDS_WEAK):
        if not numbers:
            return "methodology"
    if numbers:
        return "numeric"
    if platforms:
        return "platform"
    return "qualitative"


__all__ = ["ExtractedClaim", "extract_claims"]
