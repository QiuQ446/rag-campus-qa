# -*- coding: utf-8 -*-
import pdfplumber

path = "data/广西民族大学普通本专科学生学籍管理办法.pdf"

with pdfplumber.open(path) as pdf:
    print("总页数:", len(pdf.pages))

    for i in (0, 1):
        page = pdf.pages[i]
        text = page.extract_text() or ""
        print(f"\n===== 第 {i + 1} 页（{len(text)} 字）=====")
        print(text[:1200])
