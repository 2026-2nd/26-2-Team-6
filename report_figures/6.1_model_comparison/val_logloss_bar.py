"""6.1 모델별 검증 Log Loss 막대그래프 (보고서 그림 10).

읽기  outputs/results/step06_best.csv   계열별 채택 설정의 검증 log loss
쓰기  report_figures/6.1_model_comparison/fig6_1_val_logloss.png
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

OUT = Path(__file__).parent
RES = OUT.parents[1] / "outputs" / "results"

best = pd.read_csv(RES / "step06_best.csv", encoding="utf-8-sig")
name = {"로지스틱": "로지스틱 회귀", "xgboost": "XGBoost", "MLP": "MLP"}
setting = {
    "로지스틱": "C = 0.1",
    "xgboost": "depth 6, eta 0.05",
    "MLP": "(512, 128, 32), lr 3e-4",
}
best["label"] = best["family"].map(name)
best["setting"] = best["family"].map(setting)
best = best.sort_values("val_log_loss").reset_index(drop=True)

CHOSEN = "#2a6fdb"
OTHER = "#b8c2cf"
colors = [CHOSEN if f == "MLP" else OTHER for f in best["family"]]
xt = [f"{l}\n{s}" for l, s in zip(best["label"], best["setting"])]

# 검증 log loss, y축 확대
mlp = best["val_log_loss"].iloc[0]
fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=200)
bars = ax.bar(xt, best["val_log_loss"], color=CHOSEN, width=0.5, zorder=3)
ax.set_ylim(1.350, 1.375)
for b, v in zip(bars, best["val_log_loss"]):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.0003, f"{v:.6f}",
            ha="center", va="bottom", fontsize=10)
ax.set_ylabel("Validation Log Loss")
ax.grid(axis="y", alpha=0.3, zorder=0)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "fig6_1_val_logloss.png", bbox_inches="tight")
plt.close(fig)

