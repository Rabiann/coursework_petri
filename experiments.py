import math
import os
import statistics
from dataclasses import replace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model_a16 import A16Model, Params

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
T_END = 4 * 3600
WARMUP = 1800

NAMES = {
    "T1": "Надходження", "T2": "Виділення пам'яті", "T3": "Захоплення процесора",
    "T4": "Обробка до переривання", "T5": "Запит В/В, продовжити",
    "T6": "Запит В/В, звільнити CPU", "T7": "Кінець обробки", "T8": "Відновлення",
    "T9": "Вихід із системи", "T10": "Позиціонування", "T11": "Обмін по каналу",
}


def replicate(params, n, t_end=T_END, warmup=WARMUP, seed=100):
    return [A16Model(params, seed + i).run(t_end, warmup) for i in range(n)]


def avg(rs, key):
    return statistics.fmean(r[key] for r in rs)


def save_table(name, rows):
    with open(os.path.join(OUT, name), "w") as f:
        f.write("\n".join(rows) + "\n")
    print("\n".join(rows), "\n")


def protocol(n_events=80):
    model = A16Model(Params(), seed=7)
    net = model.net
    keys = ["P2", "P3", "P4", "P5", "P6", "P7", "P8", "P9", "P11", "P13", "P16"]
    lines = ["t, с | подія | перехід | маркер | " + " ".join(keys)]

    def trace(t, kind, tr, tok):
        if len(lines) > n_events:
            return
        name = f"{tr.name} {NAMES[tr.name.split('.')[0]]}"
        m = " ".join(str(net.place(k).marking) for k in keys)
        info = ""
        if tok is not None and tok.kind == "job":
            slots = sum(1 for x in net.place("P16").tokens if x.owner is tok)
            info = f" | mem={tok.mem} rem={tok.rem:.2f} slots={slots} disk={tok.disk}"
        lines.append(f"{t:.4f} | {kind} | {name} | {tok if tok else '•'} | {m}{info}")

    net.trace = trace
    net.run(300)
    save_table("protocol.txt", lines)


def verification(n_rep=5):
    base = Params()
    cases = [
        ("Базові значення", base),
        ("λ = 6 завд/хв", replace(base, arrival_per_min=6)),
        ("λ = 10 завд/хв", replace(base, arrival_per_min=10)),
        ("3 процесори", replace(base, n_cpu=3)),
        ("Пам'ять 262 стор.", replace(base, memory_pages=262)),
        ("Час CPU norm(5, 1.5)", replace(base, cpu_mean=5, cpu_std=1.5)),
        ("Переривання unif(0.2, 1)", replace(base, io_mean_low=0.2, io_mean_high=1)),
        ("1 диск", replace(base, n_disks=1)),
    ]
    rows = ["Варіант;λ;CPU;Пам'ять;Дисків;Час в системі;Завант. CPU;Завант. диска;Завант. каналу;"
            "Пам'ять зайнята;Черга до пам'яті;Очікування пам'яті"]
    for name, p in cases:
        rs = replicate(p, n_rep)
        disk = statistics.fmean(avg(rs, f"disk{d}_util") for d in range(1, p.n_disks + 1))
        rows.append(f"{name};{p.arrival_per_min:g};{p.n_cpu};{p.memory_pages};{p.n_disks};"
                    f"{avg(rs, 'time_in_system'):.2f};{avg(rs, 'cpu_util'):.3f};{disk:.4f};"
                    f"{avg(rs, 'channel_util'):.4f};{avg(rs, 'mem_used'):.1f};"
                    f"{avg(rs, 'mem_queue'):.2f};{avg(rs, 'mem_wait'):.2f}")
    save_table("verification.csv", rows)


def base_results(n_rep=20):
    rs = replicate(Params(), n_rep)
    keys = ["time_in_system", "time_in_system_max", "cpu_util", "disk1_util", "disk2_util",
            "disk3_util", "disk4_util", "channel_util", "mem_used", "mem_queue", "mem_queue_max",
            "mem_wait", "mem_wait_max", "cpu_queue", "cpu_queue_max", "cpu_wait", "io_queue", "io_wait"]
    rows = ["Характеристика;Середнє;σ;Мін;Макс"]
    for k in keys:
        xs = [r[k] for r in rs]
        rows.append(f"{k};{statistics.fmean(xs):.6f};{statistics.stdev(xs):.6f};{min(xs):.6f};{max(xs):.6f}")
    save_table("base_results.csv", rows)

    labels = ["CPU", "Диск 1", "Диск 2", "Диск 3", "Диск 4", "Канал", "Пам'ять"]
    vals = [avg(rs, "cpu_util")] + [avg(rs, f"disk{d}_util") for d in range(1, 5)] + \
           [avg(rs, "channel_util"), avg(rs, "mem_used") / Params().memory_pages]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar_label(ax.bar(labels, vals, color="#4c72b0"), fmt="%.3f")
    ax.set(ylim=(0, 1.1), ylabel="Коефіцієнт завантаження", title="Завантаження ресурсів")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "utilization.png"), dpi=150)
    plt.close(fig)


def transient(params, fname, n_runs=5, t_end=6 * 3600, step=60):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for i in range(n_runs):
        model = A16Model(params, seed=200 + i)
        times, tis, cpu = [], [], []
        next_t = [step]

        def sample(t, m=model):
            while t >= next_t[0]:
                times.append(next_t[0] / 60)
                tis.append(statistics.fmean(m.t_in_system) if m.t_in_system else 0.0)
                cpu.append(1 - m.net.place("P5").mean(t) / params.n_cpu)
                next_t[0] += step

        model.net.run(t_end, 0, sample)
        axes[0].plot(times, tis, lw=1, label=f"Прогін {i + 1}")
        axes[1].plot(times, cpu, lw=1, label=f"Прогін {i + 1}")
    axes[0].set(xlabel="Модельний час, хв", ylabel="Середній час в системі, с")
    axes[1].set(xlabel="Модельний час, хв", ylabel="Завантаження процесорів")
    for ax in axes:
        ax.axvline(WARMUP / 60, color="grey", ls="--", lw=1)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname), dpi=150)
    plt.close(fig)


def replications(n_pilot=20, rel_eps=0.05, beta=0.95):
    rows = ["Параметри;Відгук;Середнє;σ;ε;p"]
    for label, params in (("2 CPU", Params()), ("3 CPU", Params(n_cpu=3))):
        rs = replicate(params, n_pilot)
        for key in ("time_in_system", "cpu_util", "mem_used"):
            xs = [r[key] for r in rs]
            m, s = statistics.fmean(xs), statistics.stdev(xs)
            eps = rel_eps * m
            rows.append(f"{label};{key};{m:.4f};{s:.4f};{eps:.4f};{s ** 2 / (eps ** 2 * (1 - beta)):.1f}")
    save_table("replications.csv", rows)


def f_pvalue(f, d1, d2):
    x = d2 / (d2 + d1 * f)
    a, b = d2 / 2, d1 / 2
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                     + a * math.log(x) + b * math.log(1 - x)) / a
    c, d = 1.0, 1 - (a + b) * x / (a + 1)
    d = 1 / d
    h = d
    for m in range(1, 200):
        for num in (m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
                    -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))):
            d = 1 / (1 + num * d)
            c = 1 + num / c
            h *= d * c
    return front * h


def f_critical(d1, d2, alpha=0.05):
    lo, hi = 0.0, 100.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f_pvalue(mid, d1, d2) > alpha else (lo, mid)
    return hi


def anova2(y, alpha=0.05):
    a, b, n = len(y), len(y[0]), len(y[0][0])
    cell = [[statistics.fmean(c) for c in row] for row in y]
    ma = [statistics.fmean(row) for row in cell]
    mb = [statistics.fmean(cell[i][j] for i in range(a)) for j in range(b)]
    g = statistics.fmean(ma)
    ss_a = b * n * sum((m - g) ** 2 for m in ma)
    ss_b = a * n * sum((m - g) ** 2 for m in mb)
    ss_ab = n * sum((cell[i][j] - ma[i] - mb[j] + g) ** 2 for i in range(a) for j in range(b))
    ss_e = sum((v - cell[i][j]) ** 2 for i in range(a) for j in range(b) for v in y[i][j])
    df_e = a * b * (n - 1)
    ms_e = ss_e / df_e
    table = []
    for name, ss, df in (("A", ss_a, a - 1), ("B", ss_b, b - 1), ("AB", ss_ab, (a - 1) * (b - 1))):
        f = ss / df / ms_e
        table.append((name, ss, df, ss / df, f, f_critical(df, df_e, alpha), f_pvalue(f, df, df_e)))
    table.append(("E", ss_e, df_e, ms_e, None, None, None))
    return table


def experiment_resources(n_rep=10):
    mems = [131, 160, 200, 262]
    cpus = (2, 3, 4)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    rows = ["CPU;Пам'ять;Час в системі;Завант. CPU;Пам'ять зайнята;Черга до пам'яті"]
    y = []
    for n_cpu in cpus:
        ys = []
        y.append([])
        for m in mems:
            rs = replicate(Params(n_cpu=n_cpu, memory_pages=m), n_rep)
            y[-1].append([math.log(r["time_in_system"]) for r in rs])
            ys.append(avg(rs, "time_in_system"))
            rows.append(f"{n_cpu};{m};{ys[-1]:.2f};{avg(rs, 'cpu_util'):.3f};"
                        f"{avg(rs, 'mem_used'):.1f};{avg(rs, 'mem_queue'):.2f}")
        ax.plot(mems, ys, "o-", label=f"{n_cpu} процесори")
    ax.set(xlabel="Обсяг пам'яті, сторінок", ylabel="Час в системі, с", yscale="log")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "exp_resources.png"), dpi=150)
    plt.close(fig)
    save_table("exp_resources.csv", rows)
    names = {"A": "Кількість процесорів", "B": "Обсяг пам'яті", "AB": "Взаємодія", "E": "Похибка"}
    out = ["Процесори;Фактор;SS;df;MS;F;F крит;p"]
    for label, part in (("2, 3, 4", y), ("3, 4", y[1:])):
        for name, ss, df, ms, f, fc, p in anova2(part):
            tail = f"{f:.2f};{fc:.2f};{p:.2g}" if f is not None else "–;–;–"
            out.append(f"{label};{names[name]};{ss:.4f};{df};{ms:.5f};{tail}")
    save_table("anova.csv", out)


def proposals(n_rep=10):
    configs = [(2, 131), (2, 262), (3, 131), (3, 200), (4, 131)]
    rows = ["CPU;Пам'ять;Час в системі;Завант. CPU;Пам'ять зайнята;Черга до пам'яті"]
    for n_cpu, m in configs:
        rs = replicate(Params(n_cpu=n_cpu, memory_pages=m), n_rep)
        rows.append(f"{n_cpu};{m};{avg(rs, 'time_in_system'):.2f};{avg(rs, 'cpu_util'):.3f};"
                    f"{avg(rs, 'mem_used'):.1f};{avg(rs, 'mem_queue'):.2f}")
    save_table("proposals.csv", rows)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    protocol()
    verification()
    base_results()
    transient(Params(), "transient.png")
    transient(Params(n_cpu=3), "transient_3cpu.png")
    replications()
    experiment_resources()
    proposals()
