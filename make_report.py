"""Сводка результатов: таблицы (results/summary.md) и графики (results/figures/*.png) из готовых CSV.

uv run python make_report.py

GPU не нужен. Теория — roofline этой карты:
  t = max(FLOP / P, байты / BW)
  P  — вычислительный потолок: лучший достигнутый cuBLAS bf16 в results/gemm.csv (паспортного
       значения bf16 с fp32-аккумулятором для RTX 5070 Ti мы не использовали);
  BW — паспортные 896 GB/s и достигнутый потолок чтения памяти (лучший bf16 GEMV в results/gemm.csv,
       совпадает с отдельным замером потокового чтения ~680 GB/s).
"""

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

R = Path("results")
FIG = R / "figures"
BW_NOMINAL = 896e9
GROUP = 128
SHAPES = {"q/o_proj": (2048, 2048), "k/v_proj": (512, 2048), "gate/up_proj": (8192, 2048), "down_proj": (2048, 8192)}

# цвета: валидированная пара слотов 1-2 (blue / orange), текст — нейтральные токены
SURFACE, INK, INK2, GRID = "#f7f6f2", "#16202e", "#4a5163", "#e3e1da"
C_INT4, C_BF16, C_THEORY = "#2a78d6", "#eb6834", "#4a5163"


# --------------------------------------------------------------------------- roofline


def gemm_bytes(M, N, K, fmt):
    w = 2 * N * K if fmt == "bf16" else N * K // 2 + 2 * 2 * N * (K // GROUP)  # int4 + scales/zeros bf16
    return w + 2 * M * K + 2 * M * N


def roof_ms(M, N, K, fmt, P, BW):
    return max(2 * M * N * K / P, gemm_bytes(M, N, K, fmt) / BW) * 1e3


def geomean(x):
    x = np.asarray(list(x), dtype=float)
    return float(np.exp(np.log(x).mean()))


def load():
    gemm = pd.read_csv(R / "gemm.csv")
    gemv = pd.read_csv(R / "gemv.csv")
    model = pd.read_csv(R / "model.csv").set_index("mode")
    ppl = pd.read_csv(R / "ppl.csv")
    ppl = ppl.drop_duplicates(subset=["mode", "group_size"], keep="last")
    return gemm, gemv, model, ppl


def gemm_table(gemm, P, BW):
    rows = []
    for (shape, M), g in gemm.groupby(["shape", "M"], sort=False):
        N, K = SHAPES[shape]
        bf = g[g.variant == "bf16 F.linear"].ms.item()
        i4 = g[g.variant == "int4_matmul"].ms.item()
        tb, ti = roof_ms(M, N, K, "bf16", P, BW), roof_ms(M, N, K, "int4", P, BW)
        rows.append({
            "shape": shape, "N": N, "K": K, "M": M,
            "ai_bf16": 2 * M * N * K / gemm_bytes(M, N, K, "bf16"),
            "ai_int4": 2 * M * N * K / gemm_bytes(M, N, K, "int4"),
            "bf16_us": bf * 1e3, "int4_us": i4 * 1e3,
            "roof_bf16_us": tb * 1e3, "roof_int4_us": ti * 1e3,
            "speedup_theory": tb / ti, "speedup_fact": bf / i4,
            "eff_bf16": tb / bf, "eff_int4": ti / i4,
            "tflops_bf16": 2 * M * N * K / (bf * 1e-3) / 1e12, "tflops_int4": 2 * M * N * K / (i4 * 1e-3) / 1e12,
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- графики


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=13)
    ax.grid(True, which="major", color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def new_fig(w=12, h=6.75):
    fig, ax = plt.subplots(figsize=(w, h), dpi=160)
    fig.patch.set_facecolor(SURFACE)
    style(ax)
    return fig, ax


def fig_roofline(t, P, BW_ach, path):
    fig, ax = new_fig()
    ai = np.logspace(-0.3, 3.6, 200)
    # подписи потолков — в легенде: на самих линиях они ложатся на точки int4, которые идут вплотную к крыше
    ax.plot(ai, np.minimum(P, ai * BW_NOMINAL) / 1e12, color=GRID, lw=2, zorder=1,
            label="roofline по паспорту памяти 896 GB/s")
    ax.plot(ai, np.minimum(P, ai * BW_ach) / 1e12, color=C_THEORY, lw=2, zorder=2,
            label=f"roofline: память {BW_ach / 1e9:.0f} GB/s, вычисления {P / 1e12:.0f} TFLOPS (достигнуто)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.3, 5000)
    ax.set_ylim(0.15, 250)
    for _, r in t.iterrows():  # пара bf16 -> int4 одного умножения
        ax.annotate("", (r.ai_int4, r.tflops_int4), (r.ai_bf16, r.tflops_bf16),
                    arrowprops=dict(arrowstyle="-", color=GRID, lw=1), zorder=3)
    kw = dict(s=70, edgecolors=SURFACE, linewidths=2, zorder=4)
    ax.scatter(t.ai_bf16, t.tflops_bf16, color=C_BF16, label="bf16, cuBLAS", **kw)
    ax.scatter(t.ai_int4, t.tflops_int4, color=C_INT4, label="int4, наш кернель", **kw)
    for M in (1, 16, 128, 2048):  # подписи M только для gate/up — выборочно
        r = t[(t["shape"] == "gate/up_proj") & (t.M == M)].iloc[0]
        ax.annotate(f"M={M}", (r.ai_int4, r.tflops_int4), (8, -16), textcoords="offset points",
                    color=INK, fontsize=12)
    ax.set_xlabel("арифметическая интенсивность, FLOP / байт", color=INK, fontsize=14)
    ax.set_ylabel("TFLOPS", color=INK, fontsize=14)
    leg = ax.legend(loc="lower right", fontsize=13, frameon=False)
    for txt in leg.get_texts():
        txt.set_color(INK)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def fig_speedup(gemv, t, P, BW, path):
    # M = 1..16 из bench_gemv (каждый путь отдельно), M >= 128 из bench_gemm
    small = gemv.groupby("M").apply(lambda g: pd.Series({
        "fact": geomean(g.bf16_ms / g.auto_ms), "lo": (g.bf16_ms / g.auto_ms).min(),
        "hi": (g.bf16_ms / g.auto_ms).max()}), include_groups=False)
    big = t[t.M >= 128].groupby("M").apply(lambda g: pd.Series({
        "fact": geomean(g.speedup_fact), "lo": g.speedup_fact.min(), "hi": g.speedup_fact.max()}),
        include_groups=False)
    fact = pd.concat([small, big]).sort_index()
    theory = t.groupby("M").speedup_theory.apply(geomean)
    theory_small = pd.Series({M: geomean(
        [roof_ms(M, N, K, "bf16", P, BW) / roof_ms(M, N, K, "int4", P, BW) for N, K in SHAPES.values()])
        for M in (2, 4, 8)})
    theory = pd.concat([theory, theory_small]).sort_index()

    fig, ax = new_fig()
    x = fact.index.values
    ax.fill_between(x, fact.lo, fact.hi, color=C_INT4, alpha=0.10, lw=0)
    ax.plot(theory.index, theory.values, color=C_THEORY, lw=2, marker="o", ms=6, mec=SURFACE, mew=2,
            label="теория (roofline)")
    ax.plot(x, fact.fact, color=C_INT4, lw=2, marker="o", ms=8, mec=SURFACE, mew=2,
            label="факт, среднее геом. по 4 слоям (полоса — min…max)")
    ax.axhline(1.0, color=INK2, lw=1)
    ax.annotate("= скорость bf16", (1700, 1.03), color=INK2, fontsize=12, ha="right")
    ax.annotate(f"×{fact.fact.iloc[0]:.2f}", (x[0], fact.fact.iloc[0]), (10, 6), textcoords="offset points",
                color=INK, fontsize=13)
    ax.annotate(f"×{fact.fact.iloc[-1]:.2f}", (x[-1], fact.fact.iloc[-1]), (-10, -22), textcoords="offset points",
                color=INK, fontsize=13, ha="right")
    ax.annotate(f"×{theory.iloc[0]:.2f}", (theory.index[0], theory.iloc[0]), (10, 6), textcoords="offset points",
                color=INK2, fontsize=13)
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16, 128, 512, 2048])
    ax.set_xticklabels(["1", "2", "4", "8", "16", "128", "512", "2048"])
    ax.set_xlabel("M — токенов в одном умножении", color=INK, fontsize=14)
    ax.set_ylabel("ускорение int4 к bf16, ×", color=INK, fontsize=14)
    ax.set_ylim(0, 4.2)
    leg = ax.legend(loc="upper right", fontsize=13, frameon=False)
    for txt in leg.get_texts():
        txt.set_color(INK)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    return fact, theory


def fig_ppl(ppl, path):
    fig, ax = new_fig(12, 6.75)
    bf = ppl[ppl["mode"] == "bf16"].iloc[0]
    q = ppl[ppl["mode"] == "int4"].copy()
    q["g"] = q.group_size.astype(int)
    ax.axhline(bf.ppl, color=INK2, lw=1)
    ax.scatter([bf.model_mib], [bf.ppl], s=110, color=C_BF16, edgecolors=SURFACE, linewidths=2, zorder=4,
               label="bf16")
    ax.scatter(q.model_mib, q.ppl, s=110, color=C_INT4, edgecolors=SURFACE, linewidths=2, zorder=4,
               label="int4 (RTN)")
    ax.annotate(f"bf16: {bf.ppl:.2f}", (bf.model_mib, bf.ppl), (-12, 12), textcoords="offset points",
                color=INK, fontsize=13, ha="right")
    names = {128: "g128", 64: "g64", 32: "g32", -1: "per-channel"}
    for _, r in q.iterrows():
        ax.annotate(f"{names[r.g]}: {r.ppl:.2f} (+{(r.ppl / bf.ppl - 1) * 100:.0f}%)", (r.model_mib, r.ppl),
                    (12, -4), textcoords="offset points", color=INK, fontsize=13)
    ax.set_xlabel("память модели, MiB", color=INK, fontsize=14)
    ax.set_ylabel("perplexity, wikitext2 (меньше — лучше)", color=INK, fontsize=14)
    ax.set_xlim(800, 2600)
    ax.set_ylim(11, 25)
    leg = ax.legend(loc="upper right", fontsize=13, frameon=False)
    for txt in leg.get_texts():
        txt.set_color(INK)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


# --------------------------------------------------------------------------- сводка


def md_table(df, cols, fmt):
    head = "| " + " | ".join(cols) + " |\n|" + "|".join("---:" if i else "---" for i in range(len(cols))) + "|\n"
    return head + "".join("| " + " | ".join(f(r) for f in fmt) + " |\n" for _, r in df.iterrows())


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    gemm, gemv, model, ppl = load()
    bf16 = gemm[gemm.variant == "bf16 F.linear"]
    P = bf16.tflops.max() * 1e12
    BW_ach = bf16.gbps.max() * 1e9
    t = gemm_table(gemm, P, BW_ach)

    fig_roofline(t, P, BW_ach, FIG / "roofline.png")
    fact, theory = fig_speedup(gemv, t, P, BW_ach, FIG / "speedup_vs_m.png")
    fig_ppl(ppl, FIG / "ppl_vs_memory.png")

    b, q = model.loc["bf16"], model.loc["int4"]
    kv = 16 * 2 * 8 * 64 * 2 * 200  # KV-кэш ~200 токенов контекста, байт
    dec_roof = {m: (model.loc[m].model_bytes + kv) / BW for m in ("bf16", "int4") for BW in [BW_ach]}
    lin_flop = 2 * 973_078_528 * 2048
    attn_flop = 2 * 2 * 2048 ** 2 * 2048 * 16 / 2  # QK^T и PV, причинная маска
    pre_roof = (lin_flop + attn_flop) / P
    bf_ppl = ppl[ppl["mode"] == "bf16"].ppl.item()

    s = ["# Сводка результатов\n",
         "Сгенерировано `make_report.py` из `results/*.csv`. Железо и версии — `environment.json`.\n",
         f"Roofline: P = {P / 1e12:.1f} TFLOPS (лучший cuBLAS bf16), BW = {BW_ach / 1e9:.0f} GB/s "
         f"(лучший bf16 GEMV; паспорт 896 GB/s).\n",
         "\n## 1. Главное\n",
         "| Метрика | bf16 | int4 g128 | int4 / bf16 |\n|---|---:|---:|---:|\n",
         f"| Память модели | {b.model_bytes / 2**20:.0f} MiB | {q.model_bytes / 2**20:.0f} MiB | "
         f"×{b.model_bytes / q.model_bytes:.2f} меньше |\n",
         f"| Decode, CUDA graphs | {b.decode_graph_tok_s:.0f} tok/s | {q.decode_graph_tok_s:.0f} tok/s | "
         f"×{q.decode_graph_tok_s / b.decode_graph_tok_s:.2f} |\n",
         f"| Decode, `model.generate` (eager) | {b.decode_tok_s:.0f} tok/s | {q.decode_tok_s:.0f} tok/s | "
         f"×{q.decode_tok_s / b.decode_tok_s:.2f} |\n",
         f"| Prefill 2048 токенов | {b.prefill_2048_ms:.1f} мс | {q.prefill_2048_ms:.1f} мс | "
         f"×{b.prefill_2048_ms / q.prefill_2048_ms:.2f} |\n",
         f"| Perplexity wikitext2 | {bf_ppl:.2f} | {ppl[(ppl['mode'] == 'int4') & (ppl.group_size == 128)].ppl.item():.2f} | "
         f"+{(ppl[(ppl['mode'] == 'int4') & (ppl.group_size == 128)].ppl.item() / bf_ppl - 1) * 100:.0f}% |\n",
         "\n## 2. Модель: roofline против факта\n",
         "| | теория bf16 | факт bf16 | теория int4 | факт int4 | ускорение: теория | ускорение: факт |\n"
         "|---|---:|---:|---:|---:|---:|---:|\n",
         f"| Decode, мс/токен (байты весов / BW) | {dec_roof['bf16'] * 1e3:.2f} | {b.decode_graph_ms_per_token:.2f} | "
         f"{dec_roof['int4'] * 1e3:.2f} | {q.decode_graph_ms_per_token:.2f} | ×{dec_roof['bf16'] / dec_roof['int4']:.2f} | "
         f"×{b.decode_graph_ms_per_token / q.decode_graph_ms_per_token:.2f} |\n",
         f"| Prefill 2048, мс (FLOP / P) | {pre_roof * 1e3:.1f} | {b.prefill_2048_ms:.1f} | {pre_roof * 1e3:.1f} | "
         f"{q.prefill_2048_ms:.1f} | ×1.00 | ×{b.prefill_2048_ms / q.prefill_2048_ms:.2f} |\n",
         "\nDecode по профилю GPU, мс/токен:\n\n",
         "| | линейные слои | lm_head | остальное | всего |\n|---|---:|---:|---:|---:|\n"]
    for m in ("bf16", "int4"):
        r = model.loc[m]
        s.append(f"| {m} | {r.decode_gpu_linear_ms_per_token:.2f} | {r.decode_gpu_lm_head_ms_per_token:.2f} | "
                 f"{r.decode_gpu_other_ms_per_token:.2f} | {r.decode_gpu_ms_per_token:.2f} |\n")
    amdahl = (b.decode_gpu_other_ms_per_token + b.decode_gpu_lm_head_ms_per_token
              + b.decode_gpu_linear_ms_per_token / 3.76)
    s.append(f"\nАмдал: при идеальном ×3.76 на линейных слоях decode был бы "
             f"{amdahl:.2f} мс (×{b.decode_gpu_ms_per_token / amdahl:.2f}); измерено на GPU "
             f"×{b.decode_gpu_ms_per_token / q.decode_gpu_ms_per_token:.2f}.\n")

    s.append("\n## 3. GEMM: roofline против факта (время в мкс)\n\n")
    s.append(md_table(t, ["слой", "M", "bf16 факт", "bf16 roofline", "int4 факт", "int4 roofline",
                          "ускорение: теория", "ускорение: факт", "int4: % от roofline"],
                      [lambda r: r["shape"], lambda r: f"{r.M}", lambda r: f"{r.bf16_us:.1f}",
                       lambda r: f"{r.roof_bf16_us:.1f}", lambda r: f"{r.int4_us:.1f}",
                       lambda r: f"{r.roof_int4_us:.1f}", lambda r: f"×{r.speedup_theory:.2f}",
                       lambda r: f"×{r.speedup_fact:.2f}", lambda r: f"{r.eff_int4 * 100:.0f}%"]))
    s.append("\nУскорение от M (среднее геометрическое по 4 слоям):\n\n| M | теория | факт | факт min…max |\n"
             "|---:|---:|---:|---:|\n")
    for M in fact.index:
        s.append(f"| {M} | ×{theory[M]:.2f} | ×{fact.loc[M, 'fact']:.2f} | "
                 f"×{fact.loc[M, 'lo']:.2f}…×{fact.loc[M, 'hi']:.2f} |\n")

    s.append("\n## 4. Качество: perplexity wikitext2 (seqlen 2048, 141 окно)\n\n")
    pp = ppl.copy()
    pp["label"] = pp.apply(lambda r: r["mode"] if r["mode"] == "bf16" else
                           f"{r['mode']} g{int(r.group_size)}" if int(r.group_size) > 0 else
                           f"{r['mode']} per-channel", axis=1)
    s.append(md_table(pp, ["вариант", "PPL", "Δ к bf16", "ΔNLL", "память, MiB", "tok/s (prefill)"],
                      [lambda r: r.label, lambda r: f"{r.ppl:.3f}", lambda r: f"{(r.ppl / bf_ppl - 1) * 100:+.1f}%",
                       lambda r: f"{r.nll - math.log(bf_ppl):.3f}",
                       lambda r: f"{r.model_mib:.0f}" if r["mode"] != "fake4" else "—",
                       lambda r: f"{r.tok_s:.0f}"]))
    s.append("\n`fake4` — те же int4-веса, деквантизованные в обычные `nn.Linear` (cuBLAS): контроль, что кернели "
             "не добавляют ошибки.\n")
    s.append("\n## Графики\n\n![roofline](figures/roofline.png)\n\n![ускорение от M](figures/speedup_vs_m.png)\n\n"
             "![PPL и память](figures/ppl_vs_memory.png)\n")
    (R / "summary.md").write_text("".join(s), encoding="utf-8")
    print("".join(s))
    print(f"-> {R / 'summary.md'}, {FIG}/*.png")


if __name__ == "__main__":
    main()
