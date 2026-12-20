"""보고서 그림 1을 results/abc_results.json의 diff_trace로 다시 그립니다.

실행:  python train_abc.py  (JSON 생성)  →  python plot_fig1.py  (matplotlib 필요)
결과:  results/fig1_diff_trace.png
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
r = json.load(open(os.path.join(HERE, "results", "abc_results.json"), encoding="utf-8"))
b, c = r["B"]["diff_trace"], r["C"]["diff_trace"]
x = range(1, len(b) + 1)
first = r["C"]["max_diff_after_first32"]

names = {f.name for f in font_manager.fontManager.ttflist}
for n in ("Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK JP"):
    if n in names:  # 한글 글꼴이 있으면 사용
        plt.rcParams["font.family"] = n
        break
plt.rcParams["axes.unicode_minus"] = False
fig, ax = plt.subplots(figsize=(6.6, 2.5), dpi=200)
ax.plot(x, b, color="#f47230", lw=1.6)
ax.plot(x, c, color="#257de0", lw=1.6)
ax.axhline(first, color="#999999", lw=0.8, ls=(0, (3, 3)))
ax.set_yscale("log")
ax.set_ylim(1e-10, 3)
ax.set_xlim(0, 212)
for s in (40, 80, 120, 160):
    ax.axvline(s, color="#e6e6e6", lw=0.7, zorder=0)
ax.text(203, b[-1], "A vs B", va="center", fontsize=8)
ax.text(203, c[-1], "A vs C", va="center", fontsize=8)
ax.text(4, first / 5.3, f"첫 32장 후 관측된 A–C 최대 차이 ({first:.2e})", fontsize=7, color="#666666")
ax.set_xlabel("A의 갱신 시점 (32장 단위, 에포크마다 40회 × 5)", fontsize=8, color="#444444")
ax.set_ylabel("W 최대 차이 (로그)", fontsize=8, color="#444444")
ax.tick_params(labelsize=7, colors="#666666", length=2)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
for sp in ("left", "bottom"):
    ax.spines[sp].set_color("#bbbbbb")
ax.grid(axis="y", color="#eeeeee", lw=0.6)
ax.set_axisbelow(True)
fig.tight_layout()
out = os.path.join(HERE, "results", "fig1_diff_trace.png")
fig.savefig(out)
print("저장:", out)
