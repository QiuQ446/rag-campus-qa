# -*- coding: utf-8 -*-
import os
import re

import pdfplumber

DATA = "data"
NUM = "一二三四五六七八九十百零"


def load_lines(pdf_path):
    """把 PDF 每一页的文字拆成行，去掉页码和空行"""
    lines = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text() or ""
            for line in text.split("\n"):
                s = line.strip()
                if not s:
                    continue
                if re.fullmatch(r"[-—–]\s*\d+\s*[-—–]", s):
                    continue
                lines.append(s)
    return lines


def split_doc(pdf_path):
    """按「第X条」切块，并记录所属章节"""
    chunks = []
    chapter = ""
    cur = None

    for s in load_lines(pdf_path):
        m = re.match(rf"^(第[{NUM}]+章)\s*(.*)$", s)
        if m:
            chapter = (m.group(1) + " " + m.group(2)).strip()
            continue

        m = re.match(rf"^(第[{NUM}]+条)\s*(.*)$", s)
        if m:
            if cur:
                chunks.append(cur)
            cur = {"chapter": chapter, "article": m.group(1), "text": s}
        else:
            if cur is not None:
                cur["text"] += s

    if cur:
        chunks.append(cur)
    return chunks


if __name__ == "__main__":
    total = 0
    for name in sorted(os.listdir(DATA)):
        if not name.endswith(".pdf"):
            continue
        path = os.path.join(DATA, name)
        chunks = split_doc(path)
        total += len(chunks)
        lens = [len(c["text"]) for c in chunks] or [0]
        print(f"\n{name}")
        print(f"  切出 {len(chunks)} 块，平均 {sum(lens)/len(lens):.0f} 字，"
              f"最短 {min(lens)}，最长 {max(lens)}")
        if chunks:
            c = chunks[0]
            print(f"  示例：[{c['chapter']}] {c['text'][:80]}...")

    print(f"\n合计 {total} 块")
