# -*- coding: utf-8 -*-
"""混合检索：向量语义 + BM25 关键词，分数归一化后加权"""
import json

import jieba
import numpy as np
from fastembed import TextEmbedding
from rank_bm25 import BM25Okapi

MODEL = "BAAI/bge-small-zh-v1.5"
ALPHA = 0.9  # 向量权重；0.9 是权重扫描出的最佳值


def tokenize(text):
    return [w for w in jieba.cut_for_search(text) if w.strip()]


def minmax(x):
    lo, hi = float(x.min()), float(x.max())
    return (x - lo) / (hi - lo + 1e-9)


class HybridSearcher:
    def __init__(self, chunks, vectors, model, alpha=ALPHA):
        self.chunks = chunks
        self.vectors = vectors
        self.model = model
        self.alpha = alpha
        self.bm25 = BM25Okapi([tokenize(c["chapter"] + " " + c["text"]) for c in chunks])

    def search(self, question, k=3):
        q = np.array(list(self.model.embed([question]))[0], dtype=np.float32)
        q = q / np.clip(np.linalg.norm(q), 1e-10, None)

        vec_scores = minmax(self.vectors @ q)
        kw_scores = minmax(np.array(self.bm25.get_scores(tokenize(question))))

        final = self.alpha * vec_scores + (1 - self.alpha) * kw_scores
        top = np.argsort(final)[::-1][:k]

        return [(float(final[i]), self.chunks[i]) for i in top]


def build(chunks_path="chunks.json", vectors_path="vectors.npy"):
    chunks = json.load(open(chunks_path, encoding="utf-8"))
    vectors = np.load(vectors_path)
    model = TextEmbedding(MODEL)
    return HybridSearcher(chunks, vectors, model)


if __name__ == "__main__":
    chunks = json.load(open("chunks.json", encoding="utf-8"))
    vectors = np.load("vectors.npy")
    model = TextEmbedding(MODEL)
    items = json.load(open("eval_set.json", encoding="utf-8"))

    s = HybridSearcher(chunks, vectors, model)

    hit1 = hit3 = 0
    for it in items:
        hits = s.search(it["q"], k=3)
        flags = [(c["article"] == it["art"] and it["src"] in c["source"]) for _, c in hits]
        hit3 += any(flags)
        hit1 += bool(flags and flags[0])

    n = len(items)
    print(f"测试集: {n} 条  alpha={s.alpha}")
    print(f"命中率 @1: {hit1 / n * 100:.1f}%  ({hit1}/{n})")
    print(f"命中率 @3: {hit3 / n * 100:.1f}%  ({hit3}/{n})")
