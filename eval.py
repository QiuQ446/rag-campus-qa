# -*- coding: utf-8 -*-
"""评估检索效果：命中率 @1 / @3"""
import json

from fastembed import TextEmbedding

from search import load_all, search

MODEL = "BAAI/bge-small-zh-v1.5"


def main(k=3):
    with open("eval_set.json", encoding="utf-8") as f:
        items = json.load(f)

    chunks, vectors = load_all()
    model = TextEmbedding(MODEL)

    hit1 = hit3 = 0
    misses = []

    for it in items:
        hits = search(it["q"], chunks, vectors, model, k=k)
        flags = [
            (c["article"] == it["art"] and it["src"] in c["source"])
            for _, c in hits
        ]
        if any(flags):
            hit3 += 1
        if flags and flags[0]:
            hit1 += 1
        else:
            misses.append((it["q"], it["art"], [c["article"] for _, c in hits]))

    n = len(items)
    print(f"测试集: {n} 条")
    print(f"命中率 @1: {hit1 / n * 100:.1f}%  ({hit1}/{n})")
    print(f"命中率 @3: {hit3 / n * 100:.1f}%  ({hit3}/{n})")

    if misses:
        print(f"\n未命中 Top1 的 {len(misses)} 条：")
        for q, gold, got in misses:
            print(f"  问：{q}")
            print(f"    期望：{gold}   实际：{got}")


if __name__ == "__main__":
    main()
