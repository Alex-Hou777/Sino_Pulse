"""Engine 3 去重模块。

两阶段去重：
1. 精确去重：MD5(content.strip()) 相同视为完全重复
2. 模糊去重：SimHash 汉明距离 <= 3 视为近似重复
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import md5
from typing import TYPE_CHECKING

import jieba
from sinopulse.utils.logger import logger

if TYPE_CHECKING:
    from sinopulse.models.post import Post


_SIMHASH_BITS = 64
_SIMHASH_THRESHOLD = 3


@dataclass(slots=True)
class DeduplicateResult:
    """去重结果。"""

    total_input: int
    total_duplicates: int
    duplicate_ids: list[int]


def deduplicate(posts: list[Post]) -> DeduplicateResult:
    """执行两阶段去重，仅修改传入对象，不写库。"""

    total_input = len(posts)
    if total_input == 0:
        logger.info("deduplicate: exact_duplicates=0, fuzzy_duplicates=0")
        return DeduplicateResult(total_input=0, total_duplicates=0, duplicate_ids=[])

    # 先重置标记，避免重复调用时受到旧状态影响。
    for post in posts:
        post.is_duplicate = False
        post.duplicate_of = None

    exact_duplicate_count = _mark_exact_duplicates(posts)
    fuzzy_duplicate_count = _mark_fuzzy_duplicates(posts)

    duplicate_ids = [post.id for post in posts if post.is_duplicate]
    logger.info(
        "deduplicate: exact_duplicates={}, fuzzy_duplicates={}",
        exact_duplicate_count,
        fuzzy_duplicate_count,
    )

    return DeduplicateResult(
        total_input=total_input,
        total_duplicates=len(duplicate_ids),
        duplicate_ids=duplicate_ids,
    )


def _mark_exact_duplicates(posts: list[Post]) -> int:
    """第一阶段：按规范化正文哈希做精确去重。"""

    groups: dict[str, list[Post]] = defaultdict(list)
    for post in posts:
        normalized = _normalize_content(post.content)
        digest = md5(normalized.encode("utf-8")).hexdigest()
        groups[digest].append(post)

    duplicate_count = 0
    for group_posts in groups.values():
        if len(group_posts) <= 1:
            continue

        keeper = _select_keeper(group_posts)
        for post in group_posts:
            if post is keeper:
                continue
            post.is_duplicate = True
            post.duplicate_of = keeper.original_id
            duplicate_count += 1

    return duplicate_count


def _mark_fuzzy_duplicates(posts: list[Post]) -> int:
    """第二阶段：基于 SimHash 的近似去重。"""

    candidates = [post for post in posts if not post.is_duplicate]
    if len(candidates) <= 1:
        return 0

    simhashes = [_compute_simhash(_normalize_content(post.content)) for post in candidates]
    uf = _UnionFind(size=len(candidates))

    for i in range(len(candidates)):
        for j in range(i + 1, len(candidates)):
            if _hamming_distance(simhashes[i], simhashes[j]) <= _SIMHASH_THRESHOLD:
                uf.union(i, j)

    component_map: dict[int, list[int]] = defaultdict(list)
    for idx in range(len(candidates)):
        component_map[uf.find(idx)].append(idx)

    duplicate_count = 0
    for member_indexes in component_map.values():
        if len(member_indexes) <= 1:
            continue

        group_posts = [candidates[idx] for idx in member_indexes]
        keeper = _select_keeper(group_posts)

        for post in group_posts:
            if post is keeper:
                continue
            post.is_duplicate = True
            post.duplicate_of = keeper.original_id
            duplicate_count += 1

    return duplicate_count


def _select_keeper(group_posts: list[Post]) -> Post:
    """同组保留策略：互动量最高优先，id 最小兜底。"""

    return max(
        group_posts,
        key=lambda post: (
            _engagement(post),
            -(post.id or 0),
        ),
    )


def _engagement(post: Post) -> int:
    """互动量定义：likes + reposts * 2 + comments_count。"""

    likes = max(int(post.likes or 0), 0)
    reposts = max(int(post.reposts or 0), 0)
    comments_count = max(int(post.comments_count or 0), 0)
    return likes + reposts * 2 + comments_count


def _normalize_content(content: str) -> str:
    """规范化正文（不修改原始字段，仅用于比对）。"""

    return (content or "").strip()


def _compute_simhash(text: str) -> int:
    """手写 64-bit SimHash：jieba 分词 + 哈希加权。"""

    token_list = [token.strip() for token in jieba.lcut(text) if token.strip()]
    if not token_list:
        token_list = list(text) if text else ["[EMPTY]"]

    token_weights = Counter(token_list)
    vector = [0] * _SIMHASH_BITS

    for token, weight in token_weights.items():
        token_hash = _token_hash64(token)
        for bit_pos in range(_SIMHASH_BITS):
            if token_hash & (1 << bit_pos):
                vector[bit_pos] += weight
            else:
                vector[bit_pos] -= weight

    fingerprint = 0
    for bit_pos, value in enumerate(vector):
        if value > 0:
            fingerprint |= 1 << bit_pos

    return fingerprint


def _token_hash64(token: str) -> int:
    """将 token 映射到稳定的 64-bit 哈希。"""

    digest = md5(token.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


def _hamming_distance(left: int, right: int) -> int:
    """计算两个 64-bit 指纹的汉明距离。"""

    return (left ^ right).bit_count()


class _UnionFind:
    """并查集：用于将近似重复链合并为连通分量。"""

    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, node: int) -> int:
        if self.parent[node] != node:
            self.parent[node] = self.find(self.parent[node])
        return self.parent[node]

    def union(self, left: int, right: int) -> None:
        root_left = self.find(left)
        root_right = self.find(right)
        if root_left == root_right:
            return

        if self.rank[root_left] < self.rank[root_right]:
            self.parent[root_left] = root_right
        elif self.rank[root_left] > self.rank[root_right]:
            self.parent[root_right] = root_left
        else:
            self.parent[root_right] = root_left
            self.rank[root_left] += 1
