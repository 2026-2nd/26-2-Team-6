"""3.2 EDA 결과 — 보고서 3.2.1 ~ 3.2.6 의 그림과 표를 한 번에 만든다.

실행   python report/3.2/eda.py          (저장소 어디서 실행해도 된다)
읽기   final/data/scen/{2022~2026}.parquet   유형 라벨 후 분석 대상 (2022~2024 = 학습 구간)
       final/results/step04_cause_share.csv
       final/results/step04_airport_coverage.csv, step04_airport_list.json
쓰기   report/3.2/fig3_2_*.png, table3_2_*.csv

소절별 계산 범위
  3.2.1 도착 지연 분포          분석 대상 전체 7,990,969편 (2022~2026, 유형 라벨 후)
  3.2.2 원인별 누적 지연 시간   분석 대상 전체 7,990,969편 (step04 결과를 그대로 그림)
  3.2.3 예정 시각의 입력 방식   학습 구간만
  3.2.4 유형 조합별 데이터 양   학습 구간만
  3.2.5 공항별 운항 기록        학습 구간만 (step04 가 정한 공항 목록)
  3.2.6 변수와 타깃의 관계      학습 구간만

3.2.3~3.2.6 은 전처리와 모델 설계를 정하는 근거라서 평가 구간을 보지 않도록
학습 구간(2022~2024)만으로 계산한다. 3.2.1 과 3.2.2 는 데이터를 묘사하는 표로,
모델에 들어간 분석 대상 전체(7,990,969편)를 기준으로 한다.

그림에는 제목과 설명 글을 넣지 않는다. 설명은 보고서 본문에 쓴다.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

OUT = Path(__file__).resolve().parent
FINAL = OUT.parents[1] / "final"
RES = FINAL / "results"
SCEN = FINAL / "data" / "scen"
TRAIN_YEARS = (2022, 2023, 2024)
ALL_YEARS = (2022, 2023, 2024, 2025, 2026)

BLUE, GREY = "#2a6fdb", "#9aa3ae"
TYPES = ["정상일", "항공사귀책일", "연결편붕괴일", "공역혼잡일", "날씨일"]
CLASS_LABELS = ["≤0", "0–15", "15–30", "30–60", "60–90", "90–120",
                "120–180", "180–300", "300+", "미도착"]

# 3.2.6 에서 쓰는 입력 13개
CAT = ["Reporting_Airline", "Origin", "Dest", "Month", "DayOfWeek",
       "scen_origin", "scen_dest"]
NUM = ["crs_dep_hour", "crs_arr_hour", "Distance", "CRSElapsedTime",
       "dest_arr_load", "days_to_nearest_holiday"]
QBIN = ["Distance", "CRSElapsedTime", "dest_arr_load"]   # 값이 많아 10분위로 나누는 것
LABEL = {
    "Reporting_Airline": "항공사", "Origin": "출발 공항", "Dest": "도착 공항",
    "Month": "월", "DayOfWeek": "요일", "scen_origin": "출발지 유형",
    "scen_dest": "도착지 유형", "crs_dep_hour": "예정 출발 시각",
    "crs_arr_hour": "예정 도착 시각", "Distance": "거리",
    "CRSElapsedTime": "예정 비행 시간", "dest_arr_load": "도착지 혼잡도",
    "days_to_nearest_holiday": "공휴일까지 일수",
}
FEATS = CAT + NUM

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


# --------------------------------------------------------------------------- #
# 공통
# --------------------------------------------------------------------------- #
def save_csv(df: pd.DataFrame, name: str, index: bool = False) -> None:
    df.to_csv(OUT / name, index=index, encoding="utf-8-sig")


def clean_axes(ax, grid_axis: str = "y") -> None:
    ax.grid(axis=grid_axis, alpha=0.3, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)


def save_fig(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)


def heatmap(m: pd.DataFrame, name: str, cbar_label: str, fmt: str,
            cmap: str = "Blues", vmin=None, vmax=None, size=(6.6, 5.2),
            xlabel: str | None = None, ylabel: str | None = None,
            rotate_x: bool = False) -> None:
    v = m.to_numpy(dtype="float64")
    lo = np.nanmin(v) if vmin is None else vmin
    hi = np.nanmax(v) if vmax is None else vmax
    fig, ax = plt.subplots(figsize=size, dpi=200)
    im = ax.imshow(v, cmap=cmap, vmin=lo, vmax=hi)
    dark = (lambda x: abs(x) > 0.6) if cmap == "RdBu_r" else (lambda x: x > lo + (hi - lo) * 0.55)
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):
            ax.text(j, i, format(v[i, j], fmt), ha="center", va="center", fontsize=8,
                    color="white" if dark(v[i, j]) else "black")
    if rotate_x:
        ax.set_xticks(range(v.shape[1]), m.columns, rotation=45, ha="right")
    else:
        ax.set_xticks(range(v.shape[1]), m.columns)
    ax.set_yticks(range(v.shape[0]), m.index)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel, labelpad=10)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label(cbar_label)
    cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.{0 if hi > 10 else 1}f}"))
    cb.outline.set_visible(False)
    save_fig(fig, name)


def load_train() -> pd.DataFrame:
    cols = sorted(set(FEATS) | {"FlightDate", "y_class"})
    d = pd.concat([pd.read_parquet(SCEN / f"{y}.parquet", columns=cols)
                   for y in TRAIN_YEARS], ignore_index=True)
    return d


# --------------------------------------------------------------------------- #
# 3.2.1 도착 지연 분포 — 평균 하나가 아니라 10구간 분포를 예측하는 근거
# --------------------------------------------------------------------------- #
def s321_delay_distribution() -> None:
    # 분석 대상 전체 = 유형 라벨 후 2022~2026 의 7,990,969편 (모델에 들어간 편)
    y = pd.concat([pd.read_parquet(SCEN / f"{yr}.parquet", columns=["y_class"])
                   for yr in ALL_YEARS], ignore_index=True)["y_class"]
    n = y.value_counts().reindex(range(len(CLASS_LABELS)), fill_value=0)
    t = pd.DataFrame({"구간": CLASS_LABELS, "편수": n.to_numpy(),
                      "비율(%)": (n / len(y) * 100).round(2).to_numpy()})
    save_csv(t, "table3_2_1_delay_distribution.csv")
    print(f"\n[3.2.1] 도착 지연 분포 (분석 대상 전체 {len(y):,}편)\n" + t.to_string(index=False))

    fig, ax = plt.subplots(figsize=(8, 4.4), dpi=200)
    bars = ax.bar(t["구간"], t["비율(%)"], color=[BLUE] * 9 + [GREY], width=0.65, zorder=3)
    for b, v in zip(bars, t["비율(%)"]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.2f}",
                ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, 63)
    ax.set_xlabel("도착 지연 (분)")
    ax.set_ylabel("편 비율 (%)")
    clean_axes(ax)
    save_fig(fig, "fig3_2_1_delay_distribution.png")


# --------------------------------------------------------------------------- #
# 3.2.2 원인별 누적 지연 시간 — 나쁜 날을 원인별 유형으로 나누는 근거
# --------------------------------------------------------------------------- #
def s322_cause_share() -> None:
    names = {"late_aircraft": "연결편 지연", "carrier": "항공사 귀책",
             "nas": "공역·공항 혼잡", "weather": "날씨"}
    c = pd.read_csv(RES / "step04_cause_share.csv", encoding="utf-8-sig")
    t = pd.DataFrame({"원인": c["원인"].map(names), "지연 분(합)": c["지연 분(합)"],
                      "비중(%)": (c["비중"] * 100).round(2)})
    save_csv(t, "table3_2_2_cause_share.csv")
    print("\n[3.2.2] 원인별 누적 지연 시간 (2022~2026)\n" + t.to_string(index=False))

    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=200)
    bars = ax.bar(t["원인"], t["비중(%)"], color=BLUE, width=0.6, zorder=3)
    for b, v in zip(bars, t["비중(%)"]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.2f}",
                ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, t["비중(%)"].max() * 1.15)
    ax.set_ylabel("누적 지연 시간 비중 (%)")
    clean_axes(ax)
    save_fig(fig, "fig3_2_2_cause_share.png")


# --------------------------------------------------------------------------- #
# 3.2.3 예정 시각의 입력 방식 — 시각을 숫자 하나가 아닌 범주로 넣는 근거
# --------------------------------------------------------------------------- #
def s323_hour_ontime(d: pd.DataFrame) -> None:
    # 15분 이내 도착 = 도착했고 지연 15분 이하 = y_class <= 1
    h = (d.assign(ok=d["y_class"] <= 1)
         .groupby("crs_dep_hour")
         .agg(편수=("ok", "size"), 도착률=("ok", "mean"))
         .reset_index()
         .rename(columns={"crs_dep_hour": "예정 출발 시각"}))
    h["도착률(%)"] = (h.pop("도착률") * 100).round(2)
    save_csv(h, "table3_2_3_hour_ontime.csv")
    print("\n[3.2.3] 예정 출발 시각별 15분 이내 도착률 (학습 구간)\n" + h.to_string(index=False))

    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=200)
    ax.plot(h["예정 출발 시각"], h["도착률(%)"], "o-", color=BLUE, ms=4, zorder=3)
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlim(-0.5, 23.5)
    ax.set_xlabel("예정 출발 시각 (시)")
    ax.set_ylabel("15분 이내 도착률 (%)")
    clean_axes(ax, "both")
    save_fig(fig, "fig3_2_3_hour_ontime.png")


# --------------------------------------------------------------------------- #
# 3.2.4 출발지·도착지 유형 조합별 데이터 양 — 25칸 모두 학습에 충분한지
# --------------------------------------------------------------------------- #
def s324_cell_coverage(d: pd.DataFrame) -> None:
    # 같은 공항·같은 날의 편은 같은 날씨와 혼잡을 겪어 서로 독립이 아니다.
    # 그래서 편수와 함께 서로 다른 (출발 공항, 날짜) 수와 나타난 날짜 수를 센다.
    g = d.groupby(["scen_origin", "scen_dest"])
    airport_days = (d[["scen_origin", "scen_dest", "Origin", "FlightDate"]]
                    .drop_duplicates().groupby(["scen_origin", "scen_dest"]).size())
    t = pd.DataFrame({"편수": g.size(), "출발 공항-날짜 수": airport_days,
                      "나타난 날짜 수": g["FlightDate"].nunique()}).reset_index()
    t.insert(0, "출발지 유형", t.pop("scen_origin").map(dict(enumerate(TYPES))))
    t.insert(1, "도착지 유형", t.pop("scen_dest").map(dict(enumerate(TYPES))))
    save_csv(t, "table3_2_4_cell_coverage.csv")
    print(f"\n[3.2.4] 유형 조합별 데이터 양 (학습 구간, 전체 날짜 {d['FlightDate'].nunique()}일)\n"
          + t.to_string(index=False))

    for col, name, label in [("편수", "fig3_2_4_cell_flights.png", "편수"),
                             ("출발 공항-날짜 수", "fig3_2_4_cell_airport_days.png",
                              "서로 다른 출발 공항-날짜 수")]:
        m = t.pivot(index="출발지 유형", columns="도착지 유형", values=col).loc[TYPES, TYPES]
        heatmap(m, name, label, ",.0f", xlabel="도착지 유형", ylabel="출발지 유형")


# --------------------------------------------------------------------------- #
# 3.2.5 공항별 운항 기록 — 공항을 몇 개까지 개별 범주로 둘지
# --------------------------------------------------------------------------- #
def s325_airport_coverage() -> None:
    c = pd.read_csv(RES / "step04_airport_coverage.csv", encoding="utf-8-sig")
    info = json.loads((RES / "step04_airport_list.json").read_text(encoding="utf-8"))
    keep = info["n_airports_kept"]
    summary = pd.DataFrame({
        "항목": ["학습 구간 공항 수", f"운항 {info['min_flights']:,}편 이상 공항 수",
                 "'기타'로 묶은 공항 수", "남긴 공항이 덮는 운항 비율(%)",
                 "누적 95% 규칙을 썼다면 남는 공항 수"],
        "값": pd.Series([info["n_airports_total"], keep, info["n_airports_total"] - keep,
                        round(info["coverage_reached"] * 100, 2), info["n_if_coverage_rule"]],
                       dtype="object"),
    })
    save_csv(summary, "table3_2_5_airport_summary.csv")
    print("\n[3.2.5] 공항별 운항 기록 (학습 구간)\n" + summary.to_string(index=False))

    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=200)
    ax.plot(c["순위"], c["운항수"], color=BLUE, zorder=3)
    ax.axhline(info["min_flights"], color=GREY, ls="--", lw=1, zorder=2)
    ax.set_yscale("log")
    ax.set_xlim(0, len(c) + 1)
    ax.set_xlabel("공항 순위 (운항 많은 순)")
    ax.set_ylabel("학습 구간 출발·도착 편수 (로그)")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
    clean_axes(ax, "both")
    save_fig(fig, "fig3_2_5_airport_flights.png")


# --------------------------------------------------------------------------- #
# 3.2.6 변수와 타깃의 관계 — 어떤 변수가 타깃과 관련이 크고, 입력끼리 겹치는지
# --------------------------------------------------------------------------- #
def cramers_v(a: np.ndarray, b: np.ndarray) -> float:
    """두 범주 변수의 연관 (0 = 무관, 1 = 한쪽이 다른 쪽을 완전히 결정)."""
    ct = pd.crosstab(a, b).to_numpy(dtype="float64")
    n = ct.sum()
    expected = ct.sum(1, keepdims=True) @ ct.sum(0, keepdims=True) / n
    chi2 = ((ct - expected) ** 2 / expected).sum()
    return float(np.sqrt(chi2 / (n * (min(ct.shape) - 1))))


def s326_feature_relations(d: pd.DataFrame) -> None:
    # 범주형과 수치형이 섞여 있고 타깃도 10구간 범주라서 모든 쌍을 Cramér's V 로 잰다.
    # 값이 많은 수치형 3개는 10분위로 나눈다. 공항은 step05 와 같이 '기타'로 묶는다.
    d = d.copy()
    airports = set(json.loads((RES / "step04_airport_list.json")
                              .read_text(encoding="utf-8"))["airports"])
    for c in ("Origin", "Dest"):
        d[c] = d[c].where(d[c].isin(airports), "기타")
    codes = {c: pd.factorize(pd.qcut(d[c], 10, duplicates="drop") if c in QBIN else d[c])[0]
             for c in FEATS}
    names = [LABEL[c] for c in FEATS]

    # 1) 입력 → 타깃
    target = (pd.DataFrame({"변수": names,
                            "Cramér's V": [round(cramers_v(codes[c], d["y_class"].to_numpy()), 4)
                                           for c in FEATS]})
              .sort_values("Cramér's V", ascending=False))
    save_csv(target, "table3_2_6_feature_target.csv")
    print("\n[3.2.6] 변수와 타깃(10구간)의 Cramér's V (학습 구간)\n" + target.to_string(index=False))

    fig, ax = plt.subplots(figsize=(7, 4.8), dpi=200)
    t = target.iloc[::-1]
    bars = ax.barh(t["변수"], t["Cramér's V"], color=BLUE, height=0.6, zorder=3)
    for b, v in zip(bars, t["Cramér's V"]):
        ax.text(v + 0.003, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=9)
    ax.set_xlabel("타깃(10구간)과의 Cramér's V")
    ax.set_xlim(0, t["Cramér's V"].max() * 1.15)
    clean_axes(ax, "x")
    save_fig(fig, "fig3_2_6_feature_target.png")

    # 2) 입력끼리 Cramér's V
    n = len(FEATS)
    cv = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            cv[i, j] = cv[j, i] = cramers_v(codes[FEATS[i]], codes[FEATS[j]])
    cv = pd.DataFrame(cv, index=names, columns=names).round(3)
    save_csv(cv, "table3_2_6_feature_cramers_v.csv", index=True)
    heatmap(cv, "fig3_2_6_feature_cramers_v.png", "Cramér's V", ".2f",
            vmin=0, vmax=1, size=(8.6, 7.2), rotate_x=True)

    pairs = sorted(((names[i], names[j], cv.iat[i, j])
                    for i in range(n) for j in range(i + 1, n)), key=lambda x: -x[2])
    print("\n입력끼리 Cramér's V 상위 5쌍")
    for a, b, v in pairs[:5]:
        print(f"  {a} – {b}: {v:.3f}")

    # 3) 수치형끼리 Spearman 순위상관
    sp = d[NUM].rank().corr().round(3)
    sp.index = sp.columns = [LABEL[c] for c in NUM]
    save_csv(sp, "table3_2_6_numeric_spearman.csv", index=True)
    print("\n수치형 Spearman 순위상관\n" + sp.to_string())
    heatmap(sp, "fig3_2_6_numeric_spearman.png", "Spearman 상관계수", ".2f",
            cmap="RdBu_r", vmin=-1, vmax=1, size=(6.4, 5.2), rotate_x=True)


def main() -> None:
    s321_delay_distribution()
    s322_cause_share()
    d = load_train()
    print(f"\n학습 구간 {len(d):,} 편")
    s323_hour_ontime(d)
    s324_cell_coverage(d)
    s325_airport_coverage()
    s326_feature_relations(d)


if __name__ == "__main__":
    main()
