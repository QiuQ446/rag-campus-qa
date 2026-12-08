# -*- coding: utf-8 -*-
"""把 chunks.json 里的文本块转成向量，并保存下来"""
import json

import numpy as np
from fastembed import TextEmbedding

MODEL = "BAAI/bge-small-zh-v1.5"


def load_chunks(path="chunks.json"):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build_vectors(chunks, model):
    # 把章节名拼进文本，提升召回
    texts = [f"{c['chapter']} {c['text']}" for c in chunks]
    vecs = np.array(list(model.embed(texts)), dtype=np.float32)
    # 归一化：之后用点积就是余弦相似度
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs / np.clip(norms, 1e-10, None)


if __name__ == "__main__":
    chunks = load_chunks()
    model = TextEmbedding(MODEL)

    vectors = build_vectors(chunks, model)
    np.save("vectors.npy", vectors)

    print(f"块数: {len(chunks)}")
    print(f"向量形状: {vectors.shape}  （块数 x 维度）")
    print(f"文件大小: {vectors.nbytes / 1024:.0f} KB")
