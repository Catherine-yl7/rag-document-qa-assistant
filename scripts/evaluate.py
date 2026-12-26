import sys
import os
import json

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from app.retrieval import hybrid_retrieve, vector_search
from app.llm import generate_answer
from app.ingestion import get_embedding

# 是否启用 RAGAS（需真实 API + 兼容的 ragas 版本）
ENABLE_RAGAS = True

# 针对当前 data/docs/test.txt 的评测集
# must_contain: 检索到的上下文应包含的关键事实词，用于算命中率
EVAL_CASES = [
    {
        "question": "P1级网络故障要求多久响应？",
        "must_contain": ["P1", "15 分钟"],
        "ground_truth": "P1为核心业务系统整体中断，要求15分钟内响应。"
    },
    {
        "question": "遇到复杂的硬件或网络故障应该怎么处理？",
        "must_contain": ["升级", "高级工程师"],
        "ground_truth": "现场无法快速处理的复杂故障，应按流程及时升级给高级工程师，并记录日志、跟踪进度。"
    },
    {
        "question": "Linux下查看实时日志和过滤ERROR用什么命令？",
        "must_contain": ["tail", "grep"],
        "ground_truth": "可使用 tail 查看实时日志，用 grep 过滤 ERROR 关键字。"
    },
    {
        "question": "数据库备份常用什么命令？能不能直接改生产库？",
        "must_contain": ["mysqldump", "备份"],
        "ground_truth": "定期执行 mysqldump 导出备份，严禁在未备份情况下直接修改生产库数据。"
    },
    {
        "question": "ERR_NET_504是什么问题？",
        "must_contain": ["ERR_NET_504", "网关超时"],
        "ground_truth": "ERR_NET_504表示网关超时，通常由后端服务响应超时或网络链路不稳定导致。"
    },
    {
        "question": "打印机离线报错PRN_OFFLINE怎么排查？",
        "must_contain": ["PRN_OFFLINE", "打印机"],
        "ground_truth": "先检查打印机电源、USB/网络连接以及打印服务状态。"
    },
    {
        "question": "账号权限遵循什么原则？离职后多久回收权限？",
        "must_contain": ["最小权限", "1 个工作日"],
        "ground_truth": "账号遵循最小权限原则，员工离职或转岗应在1个工作日内回收权限。"
    },
    {
        "question": "敏感数据导出和脱敏有什么要求？",
        "must_contain": ["脱敏", "审批"],
        "ground_truth": "敏感数据未经审批不得导出到个人设备或外传，统计报表时应对隐私字段脱敏。"
    },
    {
        "question": "运维助理实习生每周出勤和文档整理有什么要求？",
        "must_contain": ["4 天", "6 个月", "运维台账"],
        "ground_truth": "每周至少出勤4天，可连续实习6个月以上，需整理运维台账、操作手册和项目交付文档。"
    },
    {
        "question": "重复性的数据清洗任务可以用什么工具提高效率？",
        "must_contain": ["Python", "Pandas"],
        "ground_truth": "可使用Python脚本和Pandas库进行去重、处理空值并输出统计结果。"
    },
]


def evaluate_retrieval(mode: str = "hybrid", top_k: int = 5):
    """
    评估检索层：
    - Hit@K：前 K 条中是否包含全部 must_contain 关键词
    - MRR：第一个命中块排名的倒数均值
    """
    hits = 0
    reciprocal_ranks = []
    details = []

    for case in EVAL_CASES:
        q = case["question"]
        if mode == "hybrid":
            results = hybrid_retrieve(q, final_k=top_k)
            contents = [r["content"] for r in results]
        else:
            results = vector_search(q, k=top_k)
            contents = [r["content"] for r in results]

        first_hit_rank = None
        for rank, content in enumerate(contents, start=1):
            if all(keyword in content for keyword in case["must_contain"]):
                first_hit_rank = rank
                break

        hit = first_hit_rank is not None
        if hit:
            hits += 1
            reciprocal_ranks.append(1.0 / first_hit_rank)
        else:
            reciprocal_ranks.append(0.0)

        details.append({
            "question": q,
            "hit": hit,
            "rank": first_hit_rank,
        })

    hit_at_k = hits / len(EVAL_CASES)
    mrr = sum(reciprocal_ranks) / len(EVAL_CASES)

    print(f"\n========== 检索评估 [{mode}] ==========")
    print(f"命中率 Hit@{top_k}: {hit_at_k:.2%} ({hits}/{len(EVAL_CASES)})")
    print(f"MRR: {mrr:.4f}")
    for d in details:
        print(f"  [{'✓' if d['hit'] else '✗'}] rank={d['rank']} | {d['question']}")
    return hit_at_k, mrr


def build_generation_dataset(top_k: int = 5):
    """
    用真实 API 跑一遍 RAG，生成 RAGAS 所需的数据集：
    question / answer / contexts / ground_truth
    """
    questions = []
    answers = []
    contexts_list = []
    ground_truths = []

    for case in EVAL_CASES:
        q = case["question"]
        results = hybrid_retrieve(q, final_k=top_k)
        contexts = [r["content"] for r in results]
        answer = generate_answer(q, results)

        questions.append(q)
        answers.append(answer)
        contexts_list.append(contexts)
        ground_truths.append(case["ground_truth"])

        print(f"已生成: {q} -> {answer[:60]}...")

    return {
        "question": questions,
        "answer": answers,
        "contexts": contexts_list,
        "ground_truth": ground_truths,
    }


def evaluate_with_ragas():
    """
    使用真实 DeepSeek 作为评判 LLM + 本地 BGE 作为 embeddings，运行 RAGAS 指标
    """
    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.llms import LangchainLLMWrapper
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from langchain_openai import ChatOpenAI
    except ImportError as e:
        print("\n[RAGAS] 缺少依赖，请先安装：py -3.11 -m pip install datasets langchain-openai -i https://pypi.tuna.tsinghua.edu.cn/simple")
        print("具体错误：", e)
        return

    # 兼容不同版本的指标导入
    try:
        from ragas.metrics import (
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
        )
        metrics = [faithfulness, answer_relevancy, context_precision, context_recall]
    except Exception:
        from ragas.metrics import (
            Faithfulness,
            AnswerRelevancy,
            ContextPrecision,
            ContextRecall,
        )
        metrics = [Faithfulness(), AnswerRelevancy(), ContextPrecision(), ContextRecall()]

    print("\n========== 生成评估 (RAGAS + DeepSeek) ==========")
    data_dict = build_generation_dataset(top_k=5)
    dataset = Dataset.from_dict(data_dict)

    api_key = os.getenv("OPENAI_API_KEY", "")
    base_url = os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com")
    model_name = os.getenv("LLM_MODEL", "deepseek-chat")

    try:
        judge_llm = LangchainLLMWrapper(
            ChatOpenAI(
                model=model_name,
                api_key=api_key,
                base_url=base_url,
                temperature=0,
            )
        )
        judge_embeddings = LangchainEmbeddingsWrapper(get_embedding())

        result = evaluate(
            dataset=dataset,
            metrics=metrics,
            llm=judge_llm,
            embeddings=judge_embeddings,
        )
        print("\n[RAGAS 结果]")
        print(result)
        print(result.to_pandas())
    except Exception as e:
        print("\n[RAGAS 评估失败] 可能是 ragas 版本/接口差异或模型输出格式问题：")
        print(repr(e))
        print("但上面的检索评估指标仍然有效，可先用检索指标写简历。")


if __name__ == "__main__":
    # 1. 对比纯向量 vs 混合检索+重排
    hit_vec, mrr_vec = evaluate_retrieval("vector", top_k=5)
    hit_hyb, mrr_hyb = evaluate_retrieval("hybrid", top_k=5)

    print("\n========== 检索层对比汇总 ==========")
    print(f"纯向量检索      Hit@5={hit_vec:.2%}, MRR={mrr_vec:.4f}")
    print(f"混合检索+重排   Hit@5={hit_hyb:.2%}, MRR={mrr_hyb:.4f}")

    # 2. 可选：生成层 RAGAS 评估
    if ENABLE_RAGAS:
        evaluate_with_ragas()