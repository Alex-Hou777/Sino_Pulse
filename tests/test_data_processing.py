"""Engine 3 数据处理模块测试。"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import sys
import types
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from sinopulse.engines.data_processing.cleaners.deduplicator import deduplicate
from sinopulse.engines.data_processing.cleaners.noise_filter import (
    FilterConfig,
    filter_noise,
)
from sinopulse.engines.data_processing.cleaners.normalizer import normalize

# 测试环境若未安装 sentence_transformers，注入轻量桩模块以保证可导入。
if "sentence_transformers" not in sys.modules:
    stub_module = types.ModuleType("sentence_transformers")

    class _StubSentenceTransformer:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def encode(self, *args, **kwargs):
            raise NotImplementedError("Stub SentenceTransformer.encode should be patched in tests")

    stub_module.SentenceTransformer = _StubSentenceTransformer
    sys.modules["sentence_transformers"] = stub_module

from sinopulse.engines.data_processing.clustering import (
    CorpusClusterResult,
    corpus_clustering,
)
from sinopulse.engines.data_processing import clustering as clustering_module
from sinopulse.engines.data_processing.sampler import select_samples
from sinopulse.models.author import Author  # noqa: F401
from sinopulse.models.database import Base
from sinopulse.models.event import Event
from sinopulse.models.post import Post


@pytest.fixture()
def db_session() -> Session:
    """内存 SQLite 会话（StaticPool）。"""

    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSession = sessionmaker(bind=engine)
    Base.metadata.create_all(engine)
    session = TestingSession()
    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(engine)


def _create_event(session: Session, name: str = "test-event") -> Event:
    event = Event(
        name=name,
        description="unit-test",
        status="active",
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )
    session.add(event)
    session.flush()
    return event


def _create_post(
    session: Session,
    *,
    event_id: int,
    platform: str = "weibo",
    original_id: str,
    content: str,
    likes: int = 0,
    reposts: int = 0,
    comments_count: int = 0,
) -> Post:
    post = Post(
        event_id=event_id,
        platform=platform,
        original_id=original_id,
        content=content,
        likes=likes,
        reposts=reposts,
        comments_count=comments_count,
        views=0,
        source_type="crawled",
    )
    session.add(post)
    return post


def test_deduplicate_exact(db_session: Session) -> None:
    """a. MD5 完全相同，两条中低互动被标记重复。"""

    event = _create_event(db_session)
    keeper = _create_post(
        db_session,
        event_id=event.id,
        original_id="high",
        content="同一条文本",
        likes=100,
        reposts=5,
        comments_count=3,
    )
    duplicate = _create_post(
        db_session,
        event_id=event.id,
        original_id="low",
        content="同一条文本",
        likes=1,
        reposts=0,
        comments_count=0,
    )
    db_session.commit()
    db_session.refresh(keeper)
    db_session.refresh(duplicate)

    result = deduplicate([keeper, duplicate])
    assert result.total_input == 2
    assert result.total_duplicates == 1
    assert duplicate.id in result.duplicate_ids
    assert duplicate.is_duplicate is True
    assert duplicate.duplicate_of == keeper.original_id
    assert keeper.is_duplicate is False


def test_deduplicate_no_dup(db_session: Session) -> None:
    """b. 完全不同内容，无重复。"""

    event = _create_event(db_session)
    post_a = _create_post(
        db_session,
        event_id=event.id,
        original_id="a",
        content="联合国安理会今日召开紧急会议讨论停火提案",
    )
    post_b = _create_post(
        db_session,
        event_id=event.id,
        original_id="b",
        content="国际能源市场出现波动多国央行回应汇率风险",
    )
    db_session.commit()

    result = deduplicate([post_a, post_b])
    assert result.total_duplicates == 0
    assert result.duplicate_ids == []
    assert post_a.is_duplicate is False
    assert post_b.is_duplicate is False


def test_normalize_fullwidth(db_session: Session) -> None:
    """c. 全角数字/字母转半角，并写入 clean_content。"""

    event = _create_event(db_session)
    post = _create_post(
        db_session,
        event_id=event.id,
        original_id="fw",
        content="ＡＢＣ１２３",
    )
    db_session.commit()

    normalize([post])
    assert post.clean_content is not None
    assert post.clean_content == "ABC123"


def test_filter_too_short(db_session: Session) -> None:
    """d. 短文本命中 too_short。"""

    event = _create_event(db_session)
    post = _create_post(db_session, event_id=event.id, original_id="short", content="太短")
    db_session.commit()

    result = filter_noise([post], FilterConfig(min_length=10))
    assert result.total_noise == 1
    assert result.noise_breakdown.get("too_short", 0) == 1
    assert post.is_noise is True
    assert post.noise_reason == "too_short"


def test_filter_ad_keyword(db_session: Session) -> None:
    """e. 含“加微信”命中广告规则。"""

    event = _create_event(db_session)
    post = _create_post(
        db_session,
        event_id=event.id,
        original_id="ad",
        content="想了解详情请加微信咨询",
    )
    db_session.commit()

    result = filter_noise([post], FilterConfig(min_length=1))
    assert result.total_noise == 1
    assert result.noise_breakdown.get("ad_keyword", 0) == 1
    assert post.is_noise is True
    assert post.noise_reason == "ad_keyword"


def test_filter_short_video_min_length_override(db_session: Session) -> None:
    """短视频平台最短长度阈值降为 5，避免误杀。"""

    event = _create_event(db_session)
    post = _create_post(
        db_session,
        event_id=event.id,
        platform="douyin",
        original_id="dy_short",
        content="六个字内容啊",
    )
    db_session.commit()

    result = filter_noise([post], FilterConfig(min_length=10))
    assert result.total_noise == 0
    assert post.is_noise is False
    assert post.noise_reason is None


def test_filter_tieba_flood_text(db_session: Session) -> None:
    """贴吧灌水文本命中 tieba_flood。"""

    event = _create_event(db_session)
    post = _create_post(
        db_session,
        event_id=event.id,
        platform="tieba",
        original_id="tb_flood",
        content="dd",
    )
    db_session.commit()

    result = filter_noise([post], FilterConfig(min_length=10))
    assert result.total_noise == 1
    assert result.noise_breakdown.get("tieba_flood", 0) == 1
    assert post.is_noise is True
    assert post.noise_reason == "tieba_flood"


def test_filter_xhs_pure_image_note(db_session: Session) -> None:
    """小红书纯 emoji 文本命中 xhs_pure_image_note。"""

    event = _create_event(db_session)
    post = _create_post(
        db_session,
        event_id=event.id,
        platform="xiaohongshu",
        original_id="xhs_emoji",
        content="😀😀😀😀😀😀😀😀😀😀😀😀",
    )
    db_session.commit()

    result = filter_noise([post], FilterConfig(min_length=10))
    assert result.total_noise == 1
    assert result.noise_breakdown.get("xhs_pure_image_note", 0) == 1
    assert post.is_noise is True
    assert post.noise_reason == "xhs_pure_image_note"


@patch("sinopulse.engines.data_processing.clustering._import_sentence_transformer")
def test_corpus_clustering_assigns_all(mock_import_st: MagicMock, db_session: Session) -> None:
    """f. mock embedding，所有帖子都分配 cluster_id。"""

    event = _create_event(db_session)
    posts = [
        _create_post(db_session, event_id=event.id, original_id=f"c{i}", content=f"文本{i}")
        for i in range(6)
    ]
    db_session.commit()
    for post in posts:
        db_session.refresh(post)

    fake_model = MagicMock()
    fake_model.encode.return_value = np.random.RandomState(42).rand(len(posts), 16)
    mock_st_cls = MagicMock(return_value=fake_model)
    mock_import_st.return_value = mock_st_cls

    result, embeddings_out = corpus_clustering(posts, n_clusters=2, sample_per_cluster=1)
    assert result.n_clusters == 2
    assert len(result.assignments) == len(posts)
    assert embeddings_out.shape[0] == len(posts)
    assert all(post.cluster_id is not None for post in posts)


@patch("sinopulse.engines.data_processing.clustering._import_sentence_transformer")
def test_corpus_clustering_uses_resolved_local_model_path(
    mock_import_st: MagicMock,
    db_session: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """聚类编码应优先使用本地 snapshot 路径，避免联网。"""

    event = _create_event(db_session)
    posts = [
        _create_post(db_session, event_id=event.id, original_id=f"m{i}", content=f"文本{i}")
        for i in range(2)
    ]
    db_session.commit()
    for post in posts:
        db_session.refresh(post)

    fake_model = MagicMock()
    fake_model.max_seq_length = 8192
    fake_model.encode.return_value = np.random.RandomState(0).rand(len(posts), 8)
    mock_st_cls = MagicMock(return_value=fake_model)
    mock_import_st.return_value = mock_st_cls
    monkeypatch.setattr(
        clustering_module,
        "resolve_local_hf_path",
        lambda model_name: "/tmp/bge-m3-local-snapshot",
    )

    corpus_clustering(posts, n_clusters=2, sample_per_cluster=1)

    mock_st_cls.assert_called_once_with("/tmp/bge-m3-local-snapshot")
    assert fake_model.max_seq_length == 512
    assert fake_model.encode.call_args.kwargs["batch_size"] == 8


@patch("sinopulse.engines.data_processing.clustering._import_sentence_transformer")
def test_corpus_clustering_reuses_cached_embeddings(
    mock_import_st: MagicMock,
    db_session: Session,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    """相同语料二次运行时应命中磁盘缓存，避免重复编码。"""

    event = _create_event(db_session)
    posts = [
        _create_post(db_session, event_id=event.id, original_id=f"cache{i}", content=f"缓存文本{i}")
        for i in range(4)
    ]
    db_session.commit()
    for post in posts:
        db_session.refresh(post)

    fake_embeddings = np.random.RandomState(7).rand(len(posts), 6)
    fake_model = MagicMock()
    fake_model.encode.return_value = fake_embeddings
    mock_st_cls = MagicMock(return_value=fake_model)
    mock_import_st.return_value = mock_st_cls
    monkeypatch.setattr(
        clustering_module,
        "_resolve_embedding_cache_dir",
        lambda: tmp_path / "embedding_cache",
    )

    _, first_embeddings = corpus_clustering(posts, n_clusters=2, sample_per_cluster=1)
    _, second_embeddings = corpus_clustering(posts, n_clusters=2, sample_per_cluster=1)

    assert np.allclose(first_embeddings, fake_embeddings)
    assert np.allclose(second_embeddings, fake_embeddings)
    mock_st_cls.assert_called_once()
    fake_model.encode.assert_called_once()


def test_sample_selection(db_session: Session) -> None:
    """g. 每簇至少有 1 条样本。"""

    event = _create_event(db_session)
    posts = [
        _create_post(db_session, event_id=event.id, original_id=f"s{i}", content=f"样本{i}", likes=10 - i)
        for i in range(6)
    ]
    db_session.commit()
    for post in posts:
        db_session.refresh(post)

    assignments: dict[int, str] = {}
    for idx, post in enumerate(posts):
        cid = "c0" if idx < 3 else "c1"
        post.cluster_id = cid
        assignments[post.id] = cid

    cluster_result = CorpusClusterResult(
        n_clusters=2,
        assignments=assignments,
        samples={post.id: False for post in posts},
        inertia=0.0,
    )

    embeddings = np.array(
        [
            [0.10, 0.10],
            [0.11, 0.09],
            [0.09, 0.12],
            [0.80, 0.79],
            [0.78, 0.77],
            [0.81, 0.82],
        ],
        dtype=np.float64,
    )

    result = select_samples(
        posts=posts,
        cluster_result=cluster_result,
        embeddings=embeddings,
        sample_per_cluster=1,
    )

    assert result.total_clusters == 2
    counter: dict[str, int] = defaultdict(int)
    for post in posts:
        if post.is_sample:
            counter[post.cluster_id or ""] += 1
    assert counter["c0"] >= 1
    assert counter["c1"] >= 1
