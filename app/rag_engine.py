from app.retrieval import hybrid_retrieve
from app.llm import generate_answer, generate_answer_stream


def answer_question(query: str, top_k: int = 5):
    contexts = hybrid_retrieve(query, final_k=top_k)
    answer = generate_answer(query, contexts)
    return {
        "query": query,
        "answer": answer,
        "sources": [
            {
                "chunk_id": c["metadata"].get("chunk_id"),
                "source_file": c["metadata"].get("source_file"),
                "content": c["content"],
                "rerank_score": c.get("rerank_score"),
            }
            for c in contexts
        ],
    }


async def stream_answer_question(query: str, top_k: int = 5):
    contexts = hybrid_retrieve(query, final_k=top_k)
    sources = [
        {
            "chunk_id": c["metadata"].get("chunk_id"),
            "source_file": c["metadata"].get("source_file"),
            "content": c["content"],
            "rerank_score": c.get("rerank_score"),
        }
        for c in contexts
    ]
    return sources, generate_answer_stream(query, contexts)