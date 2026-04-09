"""向量化封装 — 将 BAAI/bge-m3 适配为 ChromaDB EmbeddingFunction。"""

from __future__ import annotations

try:
    from chromadb.api.types import EmbeddingFunction, Documents, Embeddings

    _HAS_CHROMADB = True
except ImportError:
    EmbeddingFunction = object  # type: ignore[misc,assignment]
    Documents = list  # type: ignore[misc,assignment]
    Embeddings = list  # type: ignore[misc,assignment]
    _HAS_CHROMADB = False

from sinopulse.utils.huggingface import resolve_local_hf_path


def _resolve_local_path(model_name: str) -> str:
    """向后兼容包装：优先解析本地 snapshot 路径。"""
    return resolve_local_hf_path(model_name)


class BGEEmbeddingFunction(EmbeddingFunction):
    """将 sentence-transformers 模型适配为 ChromaDB 的 EmbeddingFunction 协议。

    模型采用懒加载策略：初始化时仅记录模型名，首次调用时才加载模型权重，
    避免导入模块即消耗 GPU/内存。
    """

    def __init__(self, model_name: str = "BAAI/bge-m3") -> None:
        self._model_name = model_name
        self._model = None  # 延迟加载

    def _load_model(self):
        """首次使用时加载 SentenceTransformer 模型。"""
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            model_path = _resolve_local_path(self._model_name)
            self._model = SentenceTransformer(model_path)

    def __call__(self, input: Documents) -> Embeddings:
        """将文本列表编码为向量列表（ChromaDB 要求的接口）。

        参数:
            input: 待编码的文本列表

        返回:
            二维浮点数列表，每行对应一条文本的嵌入向量
        """
        self._load_model()
        embeddings = self._model.encode(input, normalize_embeddings=True)
        # sentence-transformers 返回 numpy array，ChromaDB 需要 list[list[float]]
        return embeddings.tolist()


def get_embedding_function(model_name: str = "BAAI/bge-m3") -> BGEEmbeddingFunction:
    """工厂函数 — 创建 BGEEmbeddingFunction 实例。"""
    return BGEEmbeddingFunction(model_name=model_name)
