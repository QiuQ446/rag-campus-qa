# -*- coding: utf-8 -*-
"""两阶段检索：混合召回 Top-10 → 交叉编码器重排 → Top-3"""
import json

import numpy as np
from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder

from hybrid import HybridSearcher, MODEL as EMB_MODEL

RERANK_MODEL = "BAAI/bge-reranker-base"


class TwoStageSearcher:
    def __init__(self, chunks, vectors, model, reranker, pool=10):
        self.base = HybridSearcher(chunks, vectors, model)
        self.reranker = reranker
        self.pool = pool

    def search(self, question, k=3):
        # 第一阶段：召回多一些（10 条）
        hits = self.base.search(question, k=self.pool)

        # 第二阶段：交叉编码器对 (问题, 文档) 成对打分
        docs = [f"{c['chapter']} {c['text']}" for _, c in hits]
        scores = list(self.reranker.rerank(question, docs))

        order = sorted(range(len(hits)), key=lambda i: scores[i], reverse=True)[:k]
        return [(float(scores[i]), hits[i][1]) for i in order]


def build_two_stage():
    chunks = json.load(open("chunks.json", encoding="utf-8"))
    vectors = np.load("vectors.npy")
    model = TextEmbedding(EMB_MODEL)
    reranker = TextCrossEncoder(RERANK_MODEL)
    return TwoStageSearcher(chunks, vectors, model, reranker)


if __name__ == "__main__":
    items = json.load(open("eval_set.json", encoding="utf-8"))
    s = build_two_stage()

    hit1 = hit3 = 0
    misses = []
    for it in items:
        hits = s.search(it["q"], k=3)
        flags = [(c["article"] == it["art"] and it["src"] in c["source"]) for _, c in hits]
        hit3 += any(flags)
        hit1 += bool(flags and flags[0])
        if not any(flags):
            misses.append(it["q"])

    n = len(items)
    print(f"测试集: {n} 条（两阶段检索）")
    print(f"命中率 @1: {hit1 / n * 100:.1f}%  ({hit1}/{n})")
    print(f"命中率 @3: {hit3 / n * 100:.1f}%  ({hit3}/{n})")
    if misses:
        print("\n仍未命中：")
        for q in misses:
            print("  -", q)
