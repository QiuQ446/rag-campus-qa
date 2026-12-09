# -*- coding: utf-8 -*-
"""最小 RAG：混合检索 + 生成（带出处）"""
import requests

from rerank import build_two_stage
from secret import API_KEY

API_URL = "https://api.deepseek.com/chat/completions"
MODEL_CHAT = "deepseek-chat"

PROMPT = """请只根据下面提供的材料回答问题。
如果材料中没有相关信息，直接回答"材料中没有提到"，不要编造。

材料：
{context}

问题：{question}
"""

_searcher = None


def get_searcher():
    global _searcher
    if _searcher is None:
        _searcher = build_two_stage()
    return _searcher


def ask(question, k=3):
    searcher = get_searcher()
    hits = searcher.search(question, k=k)

    context = "\n\n".join(
        f"【{c['source']} {c['article']}】{c['text']}" for _, c in hits
    )
    prompt = PROMPT.format(context=context, question=question)

    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": MODEL_CHAT,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
    }

    r = requests.post(API_URL, headers=headers, json=payload, timeout=60)
    if r.status_code != 200:
        return f"调用失败：{r.text[:200]}", []

    answer = r.json()["choices"][0]["message"]["content"]
    sources = [f"{c['source']} {c['article']}" for _, c in hits]
    return answer, sources


if __name__ == "__main__":
    questions = [
        "休学最多可以休几年",
        "国家奖学金多少钱",
        "作弊被抓两次会怎样",
        "大二还能转专业吗",
    ]

    for q in questions:
        print(f"\n{'=' * 60}\n问：{q}")
        answer, sources = ask(q)
        print(f"答：{answer}")
        print(f"出处：{sources}")
