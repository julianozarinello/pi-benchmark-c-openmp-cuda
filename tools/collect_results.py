#!/usr/bin/env python3
"""Executa uma matriz de benchmarks e preserva dados e contexto da medição."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def positive(text):
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("o valor deve ser positivo")
    return value


def command_output(command):
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=20)
        return result.stdout.strip() if result.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def read_optional(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def metrics(row, serial_seconds):
    seconds = float(row["median_s"])
    speedup = serial_seconds / seconds
    row["speedup"] = str(speedup)
    row["seconds_saved"] = str(serial_seconds - seconds)
    row["time_reduction_pct"] = str(100 * (1 - seconds / serial_seconds))
    row["cpu_efficiency"] = (str(speedup / int(row["workers"]))
                             if row["backend"] != "cuda" else "")
    return row


def label(row):
    if row["backend"] == "openmp":
        requested = row["requested_threads"]
        actual = row["workers"]
        return f"OpenMP {requested}T" + (f" ({actual} efetivos)" if actual != requested else "")
    return "Serial" if row["backend"] == "serial" else "CUDA"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "build/pi-bench")
    parser.add_argument("--terms", type=positive, nargs="+", default=[10000, 1000000, 100000000])
    parser.add_argument("--threads", type=positive, nargs="+", default=[1, 2, 4])
    parser.add_argument("--repeats", type=positive, default=7)
    parser.add_argument("--cuda", action="store_true", help="exige uma medição CUDA real; falhas interrompem a coleta")
    parser.add_argument("--out", type=Path, default=ROOT / "results/experiment")
    parser.add_argument("--build-notes", default="Flags não informadas; registre o comando de compilação.")
    args = parser.parse_args()
    if max(args.terms) > 10**12 or max(args.threads) > 65536 or args.repeats > 1000:
        parser.error("limites: terms <= 10^12, threads <= 65536, repeats <= 1000")
    binary = args.binary.resolve()
    if not binary.is_file():
        parser.error(f"binário ausente: {binary}; execute make ou make cuda")
    # Não misturar arquivos novos com resultados de uma coleta anterior.
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("o diretório de saída deve estar vazio ou não existir")
    args.out.mkdir(parents=True, exist_ok=True)
    raw = args.out / "raw"
    raw.mkdir()
    rows = []
    commands = []
    cpuinfo = read_optional("/proc/cpuinfo") or ""
    cpu_model = next((line.split(":", 1)[1].strip() for line in cpuinfo.splitlines()
                      if line.startswith("model name")), "não identificado")
    metadata = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": command_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"]),
        "working_tree_dirty": bool(command_output(["git", "-C", str(ROOT), "status", "--porcelain"])),
        "binary_sha256": digest(binary),
        "source_sha256": {str(p.relative_to(ROOT)): digest(p)
                          for folder in ["src", "include", "tools"]
                          for p in sorted((ROOT / folder).glob("*")) if p.is_file()},
        "system": f"{platform.system()} {platform.release()} {platform.machine()}",
        "cpu_model": cpu_model,
        "logical_cpus_visible": os.cpu_count(),
        "affinity_cpus": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "cgroup_cpu_max": read_optional("/sys/fs/cgroup/cpu.max"),
        "gcc": command_output(["gcc", "--version"]),
        "nvcc": command_output(["nvcc", "--version"]),
        "gpu": command_output(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]),
        "build_notes": args.build_notes,
        "environment": {k: os.environ[k] for k in ["OMP_NUM_THREADS", "OMP_PROC_BIND", "OMP_PLACES",
                         "OMP_THREAD_LIMIT", "CUDA_VISIBLE_DEVICES"] if k in os.environ},
        "terms": sorted(set(args.terms)), "requested_threads": sorted(set(args.threads)),
        "repeats": args.repeats, "cuda_measured": args.cuda,
        "order": "N crescente; serial; OpenMP por threads crescentes; CUDA opcional",
        "commands": commands,
    }
    (args.out / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    for n in sorted(set(args.terms)):
        configs = [("serial", 1)] + [("openmp", t) for t in sorted(set(args.threads))]
        if args.cuda:
            configs.append(("cuda", 0))
        serial_seconds = None
        for backend, threads in configs:
            prefix = raw / f"n{n}-{backend}-t{threads}"
            csv_path = prefix.with_suffix(".csv")
            command = [str(binary), "--terms", str(n), "--repeats", str(args.repeats),
                       "--backend", backend, "--threads", str(max(threads, 1)), "--csv", str(csv_path.resolve())]
            print(f"Medindo N={n}, {backend}, threads={threads}", flush=True)
            result = subprocess.run(command, capture_output=True, text=True, timeout=3600)
            prefix.with_suffix(".log").write_text(result.stdout + result.stderr)
            commands.append({"argv": command, "returncode": result.returncode})
            if result.returncode != 0:
                raise SystemExit(f"Coleta interrompida; consulte {prefix.with_suffix('.log')}. Não publique uma coleta parcial.")
            with csv_path.open() as stream:
                records = list(csv.DictReader(stream))
            if len(records) != 1 or records[0]["backend"] != backend:
                raise SystemExit(f"CSV inesperado: {csv_path}")
            row = records[0]
            row["requested_threads"] = str(threads)
            if backend == "serial":
                serial_seconds = float(row["median_s"])
            rows.append(metrics(row, serial_seconds))
    with (args.out / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    metadata["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    (args.out / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    largest = max(args.terms)
    report = ["# Resultados medidos", "", f"CPU: {cpu_model}.",
              f"CPUs lógicas visíveis: {os.cpu_count()}; cpu.max: `{metadata['cgroup_cpu_max']}`.",
              f"Repetições: {args.repeats}; um aquecimento completo por configuração.",
              "Tempos de parede com contexto/buffers CUDA preparados, quando aplicável.",
              "", f"## Maior problema: {largest:,} termos", "",
              "| Método | Mediana (ms) | Min–max (ms) | Speedup | Redução do tempo | Eficiência CPU | Erro absoluto |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        if int(row["terms"]) != largest:
            continue
        efficiency = f"{float(row['cpu_efficiency'])*100:.1f}%" if row["cpu_efficiency"] else "—"
        report.append(f"| {label(row)} | {float(row['median_s'])*1000:.3f} | "
                      f"{float(row['min_s'])*1000:.3f}–{float(row['max_s'])*1000:.3f} | "
                      f"{float(row['speedup']):.2f}× | {float(row['time_reduction_pct']):+.1f}% | "
                      f"{efficiency} | {float(row['abs_error']):.2e} |")
    report += ["", "Redução negativa significa que o método demorou mais que o serial.",
               "Eficiência CPU = speedup / threads efetivos; não se aplica à GPU.",
               "As faixas min–max são dispersão observada, não intervalos de confiança.",
               "", "CUDA: " + ("medido neste experimento." if args.cuda else "não medido; nenhum resultado GPU foi estimado."),
               "", "Veja summary.csv, metadata.json e raw/ para auditar os dados.",
               "Máquina compartilhada e quota de CPU podem limitar o ganho; os resultados não são universais."]
    (args.out / "REPORT.md").write_text("\n".join(report) + "\n")
    print(f"Dados e relatório: {args.out}")


if __name__ == "__main__":
    main()
