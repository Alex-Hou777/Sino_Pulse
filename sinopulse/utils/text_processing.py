"""文本处理工具模块。

提供中文社交媒体文本的清洗和预处理功能。
"""

import re
import html


# =============================================================================
# HTML 标签处理
# =============================================================================

def remove_html_tags(text: str) -> str:
    """移除文本中的 HTML 标签。

    功能：
    - 移除所有 HTML/XML 标签（如 <div>, <p>, <br/>）
    - 保留标签内的纯文本内容
    - 将 HTML 实体解码为普通字符（如 &amp; → &）

    Args:
        text: 原始文本，可能包含 HTML 标签

    Returns:
        清洗后的纯文本

    Example:
        >>> remove_html_tags("<p>Hello &amp; <b>World</b></p>")
        'Hello & World'
    """
    if not text:
        return ""
    # 先解码 HTML 实体
    decoded = html.unescape(text)
    # 移除 HTML 标签
    cleaned = re.sub(r"<[^>]+>", "", decoded)
    return cleaned.strip()


# =============================================================================
# 空白字符处理
# =============================================================================

def normalize_whitespace(text: str) -> str:
    """规范化文本中的空白字符。

    功能：
    - 将多个连续空白（空格、制表符、换行）合并为单个空格
    - 移除文本首尾空白
    - 统一全角空格为半角空格

    Args:
        text: 原始文本

    Returns:
        规范化后的文本

    Example:
        >>> normalize_whitespace("  你好   世界  \n\n  ！  ")
        '你好 世界 ！'
    """
    if not text:
        return ""
    # 统一全角空格为半角
    text = text.replace("\u3000", " ")
    # 将各类空白字符替换为单个空格
    cleaned = re.sub(r"\s+", " ", text)
    return cleaned.strip()


# =============================================================================
# URL 链接处理
# =============================================================================

def remove_urls(text: str) -> str:
    """移除文本中的 URL 链接。

    功能：
    - 移除 http/https 链接
    - 移除 www 开头的链接
    - 移除短链接（如 t.cn, bit.ly 等）

    Args:
        text: 原始文本，可能包含 URL

    Returns:
        移除 URL 后的文本

    Example:
        >>> remove_urls("访问 https://example.com 或 www.test.com 了解更多")
        '访问  或  了解更多'
    """
    if not text:
        return ""
    # 匹配 http/https 链接
    url_pattern = re.sub(
        r"https?://[^\s]+",
        "",
        text,
    )
    # 匹配 www 开头的链接
    url_pattern = re.sub(r"www\.[^\s]+", "", url_pattern)
    # 匹配常见短链接域名（可根据需要扩展）
    short_url_pattern = re.sub(
        r"[a-zA-Z0-9]+\.(t\.cn|bit\.ly|tinyurl\.com|goo\.gl|ow\.ly)/[^\s]*",
        "",
        url_pattern,
    )
    # 清理可能产生的多余空白
    return normalize_whitespace(short_url_pattern)


# =============================================================================
# 内容有效性检查
# =============================================================================

def is_valid_content(text: str, min_length: int = 10) -> bool:
    """检查文本是否为有效内容。

    有效内容的标准：
    - 非空字符串
    - 去除空白后长度不小于 min_length
    - 不只包含标点、数字、特殊字符

    Args:
        text: 待检查的文本
        min_length: 最小有效长度（字符数），默认 10

    Returns:
        是否为有效内容

    Example:
        >>> is_valid_content("这是一条有意义的评论", min_length=5)
        True
        >>> is_valid_content("123456", min_length=5)
        False
        >>> is_valid_content("", min_length=5)
        False
    """
    if not text or not isinstance(text, str):
        return False

    # 清理空白后检查长度
    cleaned = text.strip()
    if len(cleaned) < min_length:
        return False

    # 检查是否包含中文字符或字母（不只是数字和标点）
    # 匹配：中文字符 \u4e00-\u9fff，或字母 a-zA-Z
    has_meaningful_chars = bool(
        re.search(r"[\u4e00-\u9fff]|[a-zA-Z]", cleaned)
    )

    return has_meaningful_chars


# =============================================================================
# 组合清洗函数
# =============================================================================

def clean_text(text: str, remove_links: bool = True, min_length: int = 10) -> str | None:
    """执行完整的文本清洗流程。

    清洗步骤：
    1. 移除 HTML 标签
    2. 规范化空白字符
    3. 移除 URL（可选）
    4. 检查内容有效性

    Args:
        text: 原始文本
        remove_links: 是否移除 URL，默认 True
        min_length: 最小有效长度，默认 10

    Returns:
        清洗后的文本，如果无效则返回 None

    Example:
        >>> clean_text("<p>  访问 https://test.com 了解详情  </p>")
        '访问 了解详情'
        >>> clean_text("123", min_length=5)
        None
    """
    if not text:
        return None

    # 步骤 1：移除 HTML 标签
    text = remove_html_tags(text)

    # 步骤 2：规范化空白
    text = normalize_whitespace(text)

    # 步骤 3：移除 URL（可选）
    if remove_links:
        text = remove_urls(text)

    # 步骤 4：检查有效性
    if not is_valid_content(text, min_length=min_length):
        return None

    return text


__all__ = [
    "remove_html_tags",
    "normalize_whitespace",
    "remove_urls",
    "is_valid_content",
    "clean_text",
]
