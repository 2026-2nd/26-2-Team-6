"""6.2 검증 구간(2025) 경계별 '평균 예측확률 - 실제 비율'의 보정 전후 비교 (보고서 그림 11).

읽기  outputs/results/step08_reliability.csv
쓰기  report_figures/6.2_calibration/fig6_2_calibration_error_by_edge_before_after.png
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

OUT = Path(__file__).parent
RES = OUT.parents[1] / "outputs" / "results"

# 검증 2025, 보정 전후 경계별 오차를 한 그림에
r = pd.read_csv(RES / "step08_reliability.csv", encoding="utf-8-sig")
x = np.arange(len(r))
w = 0.38
fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=200)
b1 = ax.bar(x - w / 2, r["보정 전 오차"], w, color="#b8c2cf", label="보정 전", zorder=3)
b2 = ax.bar(x + w / 2, r["보정 후 오차"], w, color="#2a6fdb", label="보정 후", zorder=3)
ax.axhline(0, color="black", lw=0.8, zorder=4)
for b, v in zip(b1, r["보정 전 오차"]):
    ax.text(b.get_x() + b.get_width() / 2, v + (0.0002 if v >= 0 else -0.0002),
            f"{v:+.4f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=8)
for b, v in zip(b2, r["보정 후 오차"]):
    ax.text(b.get_x() + b.get_width() / 2, 0.0002, f"{abs(v):.0f}",
            ha="center", va="bottom", fontsize=8, color="#2a6fdb")
ax.set_xticks(x, r["경계(분)"].astype(str))
ax.set_ylim(-0.003, 0.0105)
ax.set_xlabel("경계 (분)")
ax.set_ylabel("평균 예측확률 - 실제 비율")
ax.legend(frameon=False, loc="upper right")
ax.grid(axis="y", alpha=0.3, zorder=0)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "fig6_2_calibration_error_by_edge_before_after.png", bbox_inches="tight")
plt.close(fig)
