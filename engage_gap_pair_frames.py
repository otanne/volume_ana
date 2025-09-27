# engage_gap_bar_sessions_legendfix.py
# 必要: pandas, numpy, matplotlib, scipy
# 実行（1行）:
# py -m pip install pandas numpy matplotlib scipy && py engage_gap_bar_sessions_legendfix.py -A "20250909_0910_Aチーム1時間目_緑無_frame_1s.csv" "20250909_1012_Bチーム2時間目_緑無_frame_1s.csv" -B "20250909_0910_Bチーム1時間目_緑有_frame_1s.csv" "20250909_1005_Aチーム2時間目_緑有_frame_1s.csv" --labelA 緑無 --labelB 緑有 --vad rms --rms_thresh 0.02

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

# --- 日本語フォント & 見やすさ ---
matplotlib.rcParams["font.family"] = ["Yu Gothic", "Yu Gothic UI", "Meiryo", "Noto Sans CJK JP", "DejaVu Sans"]
matplotlib.rcParams["axes.titlesize"] = 20
matplotlib.rcParams["axes.labelsize"]  = 14
matplotlib.rcParams["xtick.labelsize"] = 11
matplotlib.rcParams["ytick.labelsize"] = 12
matplotlib.rcParams["legend.fontsize"] = 12

WINDOW_SEC = 300.0  # 5分
MIN_GAP = 0.1
MAX_GAP = 5.0

# ---------- VAD ----------
def simple_vad(fr: pd.DataFrame, mode="rms", vol_thresh=0.02, rms_thresh=None, dbfs_thresh=None):
    if mode == "vol":
        if "_vol_s" not in fr.columns:
            raise ValueError("VAD mode=vol には '_vol_s' 列が必要です。")
        x = fr["_vol_s"].astype(float).to_numpy()
        speech = x > float(vol_thresh)
    elif mode == "rms":
        if "rms" not in fr.columns:
            raise ValueError("VAD mode=rms には 'rms' 列が必要です。")
        x = fr["rms"].astype(float).to_numpy()
        if rms_thresh is None:
            med = np.median(x); mad = np.median(np.abs(x - med)) + 1e-9
            thr = med + 1.5*mad
        else:
            thr = float(rms_thresh)
        speech = x > thr
    elif mode == "dbfs":
        col = "dbfs" if "dbfs" in fr.columns else ("dbfs_raw" if "dbfs_raw" in fr.columns else None)
        if col is None:
            raise ValueError("VAD mode=dbfs には 'dbfs' or 'dbfs_raw' 列が必要です。")
        x = fr[col].astype(float).to_numpy()
        if dbfs_thresh is None:
            med = np.median(x); mad = np.median(np.abs(x - med)) + 1e-9
            thr = med + 1.0*mad
        else:
            thr = float(dbfs_thresh)
        speech = x > thr
    else:
        raise ValueError("modeは 'vol' | 'rms' | 'dbfs'")
    return speech

def frames_to_segments(fr: pd.DataFrame, speech: np.ndarray):
    if len(speech) == 0 or not speech.any():
        return np.empty((0,2))
    starts = fr["t_start_sec"].to_numpy(float)
    ends   = fr["t_end_sec"].to_numpy(float)
    segs = []
    in_run = False; run_start=None; run_end=None
    for i, sp in enumerate(speech):
        if sp and not in_run:
            in_run=True; run_start=starts[i]; run_end=ends[i]
        elif sp and in_run:
            run_end=ends[i]
        elif (not sp) and in_run:
            segs.append([run_start, run_end]); in_run=False
    if in_run:
        segs.append([run_start, run_end])
    return np.array(segs, float)

def gap50_per_window(fr: pd.DataFrame, vad_mode="rms", **vad_kwargs):
    fr = fr.sort_values("t_start_sec").reset_index(drop=True)
    speech = simple_vad(fr, mode=vad_mode, **vad_kwargs)
    segs = frames_to_segments(fr, speech)
    if segs.shape[0] < 2:
        return np.array([])
    starts = segs[:,0]; ends = segs[:,1]
    gaps = starts[1:] - ends[:-1]
    win_idx = np.floor(starts[1:] / WINDOW_SEC).astype(int)
    mask = (gaps >= MIN_GAP) & (gaps <= MAX_GAP)
    gaps = gaps[mask]; win_idx = win_idx[mask]
    if len(gaps) == 0:
        return np.array([])
    out=[]
    for w in np.unique(win_idx):
        gw = gaps[win_idx==w]
        if len(gw)==0: continue
        out.append(np.median(gw))
    return np.array(out)

def session_score(path, vad_mode="rms", **vad_kwargs):
    df = pd.read_csv(path)
    need = {"t_start_sec","t_end_sec"}
    if not need.issubset(df.columns):
        raise ValueError(f"{path}: 必須列 {need} がありません。")
    g50 = gap50_per_window(df, vad_mode=vad_mode, **vad_kwargs)
    if len(g50)==0:
        return {"file": path, "gap50_median_sec": np.nan, "score_0to100": np.nan, "n_windows": 0}
    g50_med=float(np.median(g50))
    score=100.0*(1.0 - min(g50_med, MAX_GAP)/MAX_GAP)
    return {"file": path, "gap50_median_sec": g50_med, "score_0to100": score, "n_windows": int(len(g50))}

# ---------- Wilcoxon ----------
def wilcoxon_paired(a,b):
    a=np.asarray(a,float); b=np.asarray(b,float)
    m=~np.isnan(a) & ~np.isnan(b)
    if m.sum()==0:
        return np.nan, np.nan, 0
    stat, p = wilcoxon(a[m], b[m], zero_method="wilcox", alternative="two-sided", method="auto")
    return float(stat), float(p), int(m.sum())

# ---------- Plot (凡例は外に、注記は右上) ----------
def plot_session_bars(a_rows, b_rows, labelA, labelB, stat, p, out_png):
    namesA = [Path(r["file"]).stem for r in a_rows]
    namesB = [Path(r["file"]).stem for r in b_rows]
    valsA  = [r["score_0to100"] for r in a_rows]
    valsB  = [r["score_0to100"] for r in b_rows]

    labels = namesA + namesB
    values = np.array(valsA + valsB, float)
    colors = ["#4e79a7"]*len(valsA) + ["#f28e2b"]*len(valsB)

    fig, ax = plt.subplots(figsize=(13,7))
    x = np.arange(len(labels))
    ax.bar(x, values, color=colors, alpha=0.9)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylabel("EngageGap score (0–100)")
    ax.set_title("発話間ギャップ: セッション別（棒）＋Wilcoxon注記", pad=12)
    ax.set_ylim(0,100)
    ax.grid(axis="y", alpha=0.25)

    # 条件平均（破線）を追加
    meanA = float(np.nanmean(valsA)) if len(valsA) else np.nan
    meanB = float(np.nanmean(valsB)) if len(valsB) else np.nan
    lines = []
    labels_for_legend = []
    if not np.isnan(meanA):
        la = ax.axhline(meanA, color="#4e79a7", linestyle="--", linewidth=1.8)
        lines.append(la); labels_for_legend.append(f"{labelA} 平均={meanA:.1f}")
    if not np.isnan(meanB):
        lb = ax.axhline(meanB, color="#f28e2b", linestyle="--", linewidth=1.8)
        lines.append(lb); labels_for_legend.append(f"{labelB} 平均={meanB:.1f}")

    # 凡例はグラフの外（上）に配置
    if lines:
        ax.legend(lines, labels_for_legend, loc="upper center",
                  bbox_to_anchor=(0.5, 1.18), ncol=2, frameon=False)

    # Wilcoxon 注記（右上、凡例と被らない位置）
    if np.isnan(p):
        txt = "Wilcoxon: n=0"
    else:
        txt = f"Wilcoxon: n={len(valsA)}\nstat={stat:.3f}\np={p:.4f}"
    ax.text(0.98, 0.92, txt, transform=ax.transAxes,
            ha="right", va="top",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.9))

    # 上に凡例スペースを空ける
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_png, dpi=200)
    plt.close(fig)

# ---------- main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-A","--filesA", nargs="+", required=True, help="条件A（例: 緑無）のCSV群")
    ap.add_argument("-B","--filesB", nargs="+", required=True, help="条件B（例: 緑有）のCSV群")
    ap.add_argument("--labelA", default="条件A")
    ap.add_argument("--labelB", default="条件B")
    ap.add_argument("--vad", choices=["vol","rms","dbfs"], default="rms")
    ap.add_argument("--vol_thresh", type=float, default=0.02)
    ap.add_argument("--rms_thresh", type=float, default=None)
    ap.add_argument("--dbfs_thresh", type=float, default=None)
    ap.add_argument("--outdir", default="engage_gap_out")
    args = ap.parse_args()

    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    if len(args.filesA) != len(args.filesB):
        raise ValueError("ペア比較なので -A と -B のファイル数は同じにしてください。")

    rowsA, rowsB = [], []
    print(f"=== {args.labelA} vs {args.labelB} | VAD={args.vad} ===")
    for fA, fB in zip(args.filesA, args.filesB):
        rA = session_score(fA, vad_mode=args.vad,
                           vol_thresh=args.vol_thresh,
                           rms_thresh=args.rms_thresh,
                           dbfs_thresh=args.dbfs_thresh)
        rB = session_score(fB, vad_mode=args.vad,
                           vol_thresh=args.vol_thresh,
                           rms_thresh=args.rms_thresh,
                           dbfs_thresh=args.dbfs_thresh)
        rowsA.append(rA); rowsB.append(rB)
        print(f"- ペア: {Path(fA).name}  vs  {Path(fB).name}")
        print(f"  {args.labelA}: Gap50={rA['gap50_median_sec']:.3f}s  Score={rA['score_0to100']:.1f}  (n_win={rA['n_windows']})")
        print(f"  {args.labelB}: Gap50={rB['gap50_median_sec']:.3f}s  Score={rB['score_0to100']:.1f}  (n_win={rB['n_windows']})")

    dfA = pd.DataFrame(rowsA).assign(cond=args.labelA, pair_idx=np.arange(len(rowsA)))
    dfB = pd.DataFrame(rowsB).assign(cond=args.labelB, pair_idx=np.arange(len(rowsB)))
    results = pd.concat([dfA, dfB], ignore_index=True)
    res_path = outdir / "engage_gap_results.csv"
    results.to_csv(res_path, index=False, encoding="utf-8-sig")
    print(f"\n結果CSV: {res_path}")

    a = dfA["score_0to100"].to_numpy(float)
    b = dfB["score_0to100"].to_numpy(float)
    stat, p, n = wilcoxon_paired(a, b)
    if n == 0:
        print("\nWilcoxon: 有効なペアがありません（NaNのみ）。")
    else:
        diff_med = float(np.nanmedian(b - a))
        print("\n=== Wilcoxon 符号付順位検定 ===")
        print(f"有効ペア数: {n}")
        print(f"統計量: {stat:.3f}")
        print(f"p値: {p:.6f}")
        print(f"中央値差（{args.labelB}-{args.labelA}）: {diff_med:+.2f} 点")

    out_png = outdir / "engage_gap_bar_sessions.png"
    plot_session_bars(rowsA, rowsB, args.labelA, args.labelB, stat, p, out_png)
    print(f"図: {out_png}")

if __name__ == "__main__":
    main()
