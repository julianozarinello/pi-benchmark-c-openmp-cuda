#!/usr/bin/env python3
"""Gera PNG e SVG de uma coleta real; requer matplotlib."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from collect_results import label


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="prefixo dos arquivos PNG e SVG")
    args = parser.parse_args()
    with args.summary.open() as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        parser.error("CSV sem resultados")
    groups = {}
    for row in rows:
        groups.setdefault(label(row), []).append(row)
    largest = max(int(r["terms"]) for r in rows)
    selected = [r for r in rows if int(r["terms"]) == largest]
    palette = ["#54657a", "#087e8b", "#1371cd", "#9c4eaf", "#d27618", "#2b8c51"]
    colors = {name: palette[i % len(palette)] for i, name in enumerate(groups)}
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "svg.fonttype": "none"})
    fig, (ax, curves) = plt.subplots(1, 2, figsize=(14, 5.8), gridspec_kw={"width_ratios": [1, 1.15]})
    for index, row in enumerate(selected):
        median = float(row["median_s"])*1000
        ax.barh(index, median, color=colors[label(row)], height=.57)
        ax.errorbar(median, index,
                    xerr=[[max(0, median-float(row["min_s"])*1000)],
                          [max(0, float(row["max_s"])*1000-median)]],
                    fmt="none", ecolor="#182938", capsize=4)
        ax.annotate(f"{median:.2f} ms · {float(row['speedup']):.2f}×", (median, index),
                    xytext=(7, -19), textcoords="offset points", fontsize=10)
    ax.set_yticks(range(len(selected)), [label(r) for r in selected])
    ax.invert_yaxis()
    ax.set_xlim(0, max(float(r["max_s"])*1000 for r in selected)*1.45)
    ax.set_xlabel("Tempo de parede (ms) — menor é melhor")
    ax.set_title(f"{largest:,} termos\nMediana e faixa mínimo–máximo", loc="left", weight="bold")
    ax.grid(axis="x", alpha=.15)
    ax.set_axisbelow(True)
    for name, records in groups.items():
        records = sorted(records, key=lambda r: int(r["terms"]))
        curves.semilogx([int(r["terms"]) for r in records],
                        [float(r["speedup"]) for r in records], "o-",
                        label=name, color=colors[name], linewidth=2)
    curves.axhline(1, color="#54657a", linestyle="--", linewidth=1)
    curves.set_xlabel("Quantidade de termos (escala logarítmica)")
    curves.set_ylabel("Speedup = tempo serial / tempo do método")
    curves.set_ylim(bottom=0)
    curves.set_title("O tamanho do problema muda o ganho\nAcima de 1×: mais rápido que o serial", loc="left", weight="bold")
    curves.grid(alpha=.2)
    curves.legend(loc="best", fontsize=10)
    gpu = any(r["backend"] == "cuda" for r in rows)
    metadata_path = args.summary.parent / "metadata.json"
    hardware = "Contexto de hardware: consulte metadata.json."
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        quota = metadata.get("cgroup_cpu_max") or "não informada"
        hardware = (f"CPU: {metadata.get('cpu_model', 'não informada')} · "
                    f"{metadata.get('logical_cpus_visible', '?')} CPUs visíveis · cpu.max: {quota}")
    fig.suptitle("Cálculo de PI: o mesmo trabalho, diferentes formas de executar", fontsize=16, weight="bold", y=.99)
    fig.text(.02, .02, hardware + "\nMedições reais · double · Leibniz · aquecimento excluído · " +
             ("CUDA: tempo total da operação já preparada" if gpu else "CUDA não medido: sem resultado estimado") +
             "\nFonte: CSV e contexto de hardware versionados junto ao gráfico. Min–max não é intervalo de confiança.", fontsize=9)
    fig.tight_layout(rect=[0, .12, 1, .91], w_pad=3)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for extension in ["png", "svg"]:
        path = args.out.with_suffix("." + extension)
        fig.savefig(path, dpi=180, facecolor="white")
        if extension == "svg":
            path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
        print(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
