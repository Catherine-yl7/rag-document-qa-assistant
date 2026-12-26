import os
import jieba
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from app.ingestion import load_vectorstore

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

RERANK_MODEL = "BAAI/bge-reranker-base"

_vectorstore = None
_reranker = None
_bm25_data = None  # (documents_list, bm25_model)


def get_vectorstore():
    global _vectorstore
    if _vectorstore is None:
        _vectorstore = load_vectorstore()
    return _vectorstore


def get_reranker():
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(RERANK_MODEL)
    return _reranker


def tokenize_zh(text: str):
    """中文分词，供 BM25 使用"""
    return list(jieba.cut(text))


def init_bm25():
    """从 Chroma 中拿出所有文本块，建立 BM25 索引"""
    global _bm25_data
    if _bm25_data is not None:
        return _bm25_data

    vs = get_vectorstore()
    data = vs.get()
    documents = data.get("documents", [])
    metadatas = data.get("metadatas", [])

    tokenized_corpus = [tokenize_zh(doc) for doc in documents]
    bm25 = BM25Okapi(tokenized_corpus)
    # 保存原文、元数据和 BM25 模型
    _bm25_data = (documents, metadatas, bm25)
    return _bm25_data


def bm25_search(query: str, k: int = 10):
    documents, metadatas, bm25 = init_bm25()
    tokenized_query = tokenize_zh(query)
    scores = bm25.get_scores(tokenized_query)
    top_indices = np.argsort(scores)[::-1][:k]

    results = []
    for idx in top_indices:
        results.append({
            "content": documents[idx],
            "metadata": metadatas[idx] if idx < len(metadatas) else {},
            "score": float(scores[idx]),
        })
    return results


def vector_search(query: str, k: int = 10):
    vs = get_vectorstore()
    docs = vs.similarity_search(query, k=k)
    return [
        {
            "content": d.page_content,
            "metadata": d.metadata,
            "score": None,
        }
        for d in docs
    ]


def rrf_fusion(vector_results, bm25_results, k: int = 60, top_n: int = 15):
    """Reciprocal Rank Fusion：只看排名融合两路结果"""
    scores = {}
    content_map = {}

    for results in (vector_results, bm25_results):
        for rank, item in enumerate(results):
            text = item["content"]
            content_map[text] = item
            scores[text] = scores.get(text, 0.0) + 1.0 / (k + rank + 1)

    ranked_texts = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_n]
    return [
        {**content_map[text], "rrf_score": score}
        for text, score in ranked_texts
    ]


def rerank(query: str, candidates, top_k: int = 5):
    """用 Cross-Encoder 对候选精排"""
    if not candidates:
        return []
    model = get_reranker()
    pairs = [(query, item["content"]) for item in candidates]
    scores = model.predict(pairs)

    for item, score in zip(candidates, scores):
        item["rerank_score"] = float(score)

    ranked = sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)
    return ranked[:top_k]


def hybrid_retrieve(query: str, recall_k: int = 10, final_k: int = 5):
    """完整检索流程：向量 + BM25 -> RRF 融合 -> CrossEncoder 重排"""
    vec_res = vector_search(query, k=recall_k)
    bm25_res = bm25_search(query, k=recall_k)
    fused = rrf_fusion(vec_res, bm25_res)
    top_docs = rerank(query, fused, top_k=final_k)
    return top_docs