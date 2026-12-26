import os
from dotenv import load_dotenv
from openai import OpenAI, AsyncOpenAI

load_dotenv()

API_KEY = os.getenv("OPENAI_API_KEY", "")
BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com")
MODEL_NAME = os.getenv("LLM_MODEL", "deepseek-chat")


def is_mock_mode() -> bool:
    return (not API_KEY) or API_KEY.startswith("sk-placeholder")


def build_prompt(query: str, contexts) -> str:
    context_text = "\n\n".join(
        f"[来源 {i + 1}] {item['content']}" for i, item in enumerate(contexts)
    )
    return f"""你是一个严谨的企业知识库助手。请只根据下面提供的资料回答问题。
如果资料中不足以回答，请明确说“根据现有资料无法确定”，不要编造。
回答时请在句末标注引用来源编号，例如 [来源 1]。

资料：
{context_text}

用户问题：{query}

回答："""


def get_client() -> OpenAI:
    return OpenAI(api_key=API_KEY, base_url=BASE_URL)


def get_async_client() -> AsyncOpenAI:
    return AsyncOpenAI(api_key=API_KEY, base_url=BASE_URL)


def generate_answer(query: str, contexts) -> str:
    """同步非流式生成"""
    prompt = build_prompt(query, contexts)

    if is_mock_mode():
        preview = contexts[0]["content"][:150] if contexts else "无检索结果"
        return f"[Mock模式，未配置真实API Key]\n问题：{query}\n检索到的最相关资料片段：{preview}..."

    client = get_client()
    resp = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
    )
    return resp.choices[0].message.content


async def generate_answer_stream(query: str, contexts):
    """异步流式生成器，供 SSE 使用"""
    prompt = build_prompt(query, contexts)

    if is_mock_mode():
        text = generate_answer(query, contexts)
        for ch in text:
            yield ch
        return

    client = get_async_client()
    stream = await client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
        stream=True,
    )
    async for chunk in stream:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta.content
        if delta:
            yield delta