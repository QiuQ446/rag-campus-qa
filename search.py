# -*- coding: utf-8 -*-
"""检索：给定问题，找出最相关的文本块"""
import json

import numpy as np
from fastembed import TextEmbedding

MODEL = "BAAI/bge-small-zh-v1.5"


def load_all():
    with open("chunks.json", encoding="utf-8") as f:
        chunks = json.load(f)
    vectors = np.load("vectors.npy")
    return chunks, vectors


def search(question, chunks, vectors, model, k=3):
    q = np.array(list(model.embed([question]))[0], dtype=np.float32)
    q = q / np.clip(np.linalg.norm(q), 1e-10, None)

    scores = vectors @ q                      # 余弦相似度
    top = np.argsort(scores)[::-1][:k]

    return [(float(scores[i]), chunks[i]) for i in top]


if __name__ == "__main__":
    chunks, vectors = load_all()
    model = TextEmbedding(MODEL)

    questions = [
        "补考不及格怎么办",
        "我想休学一年，需要什么条件",
        "国家奖学金多少钱",
    ]

    for q in questions:
        print(f"\n{'=' * 50}\n问：{q}")
        for score, c in search(q, chunks, vectors, model, k=3):
            print(f"  [{score:.3f}] {c['article']}  （{c['source'][:6]}…）")
            print(f"      {c['text'][:70]}…")
