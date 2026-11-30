import random
import statistics
from dataclasses import dataclass

from petri_net import Arc, PetriNet, Place, Token, Transition


@dataclass
class Params:
    arrival_per_min: float = 12.0
    memory_pages: int = 131
    n_cpu: int = 2
    n_disks: int = 4
    cpu_mean: float = 10.0
    cpu_std: float = 3.0
    io_mean_low: float = 2.0
    io_mean_high: float = 10.0
    mem_low: int = 20
    mem_high: int = 60
    seek_max: float = 0.075
    h_max: float = 25.0


def new_job(p, t):
    mem = random.randint(p.mem_low, p.mem_high)
    cpu = max(0.1, random.gauss(p.cpu_mean, p.cpu_std))
    return Token("job", mem=mem, prio=1.0 / mem, rem=cpu,
                 io_mean=random.uniform(p.io_mean_low, p.io_mean_high),
                 disk=random.randint(1, p.n_disks), burst=0.0,
                 t_arrive=t, t_queue=t, wait_cpu=0.0)


def burst_time(job):
    job.burst = min(random.expovariate(1.0 / job.io_mean), job.rem)
    return job.burst


class A16Model:
    IO_SLOTS = 2

    def __init__(self, params=None, seed=None):
        self.p = params or Params()
        if seed is not None:
            random.seed(seed)
        self.warmup = 0.0
        self.t_in_system, self.wait_mem, self.wait_cpu, self.wait_io = [], [], [], []
        self.net = self._build()

    def _rec(self, lst, t, value):
        if t >= self.warmup:
            lst.append(value)

    def _build(self):
        p = self.p
        by_prio = lambda j: -j.prio
        mem = lambda j: j.mem
        slot = lambda job: Token("slot", owner=job)

        P1 = Place("P1", 1)
        P2 = Place("P2", order=by_prio)
        P3 = Place("P3", p.memory_pages)
        P4 = Place("P4", order=by_prio)
        P5 = Place("P5", p.n_cpu)
        P6, P7, P8, P9, P10, P11 = (Place(f"P{i}") for i in range(6, 12))
        P13, P14, P16 = Place("P13", 1), Place("P14"), Place("P16")
        P12 = [Place(f"P12.{d}", 1) for d in range(1, p.n_disks + 1)]
        P15 = [Place(f"P15.{d}") for d in range(1, p.n_disks + 1)]

        def set_queue_time(j, t):
            j.t_queue = t

        def start_cpu(j, t):
            j.wait_cpu += t - j.t_queue

        def end_burst(j, t):
            j.rem -= j.burst
            if j.rem < 1e-9:
                j.rem = 0.0

        def new_request(j):
            return Token("io", job=j, disk=j.disk, t_queue=self.net.t)

        def job_exit(j, t):
            self._rec(self.t_in_system, t, t - j.t_arrive)
            self._rec(self.wait_cpu, t, j.wait_cpu)

        ts = [
            Transition("T1", [Arc(P1)], [Arc(P1), Arc(P2, make=lambda _: new_job(p, self.net.t))],
                       delay=lambda _: random.expovariate(p.arrival_per_min / 60.0)),
            Transition("T2", [Arc(P2, carrier=True), Arc(P3, mem)],
                       [Arc(P4, carrier=True), Arc(P16, self.IO_SLOTS, make=slot)],
                       head_only=True, on_exit=set_queue_time,
                       on_enter=lambda j, t: self._rec(self.wait_mem, t, t - j.t_arrive)),
            Transition("T3", [Arc(P4, carrier=True), Arc(P5)], [Arc(P6, carrier=True)],
                       head_only=True, on_enter=start_cpu),
            Transition("T4", [Arc(P6, carrier=True)], [Arc(P7, carrier=True)],
                       delay=burst_time, on_exit=end_burst),
            Transition("T5", [Arc(P7, carrier=True), Arc(P16, 2, info=True, own=True), Arc(P16, 1, own=True)],
                       [Arc(P6, carrier=True), Arc(P11, make=new_request)],
                       guard=lambda j: j.rem > 0, priority=1),
            Transition("T6", [Arc(P7, carrier=True), Arc(P16, 1, own=True)],
                       [Arc(P8, carrier=True), Arc(P5), Arc(P11, make=new_request)],
                       guard=lambda j: j.rem > 0),
            Transition("T7", [Arc(P7, carrier=True)], [Arc(P9, carrier=True), Arc(P5)],
                       guard=lambda j: j.rem == 0),
            Transition("T8", [Arc(P8, carrier=True), Arc(P16, 1, info=True, own=True)],
                       [Arc(P4, carrier=True)], on_exit=set_queue_time),
            Transition("T9", [Arc(P9, carrier=True), Arc(P16, self.IO_SLOTS, own=True)],
                       [Arc(P3, mem), Arc(P10)], on_enter=job_exit),
        ]
        for d in range(1, p.n_disks + 1):
            ts.append(Transition(
                f"T10.{d}", [Arc(P11, carrier=True), Arc(P12[d - 1])], [Arc(P15[d - 1], carrier=True)],
                delay=lambda _: random.uniform(0.0, p.seek_max),
                guard=lambda r, d=d: r.disk == d,
                on_enter=lambda r, t: self._rec(self.wait_io, t, t - r.t_queue)))
            ts.append(Transition(
                f"T11.{d}", [Arc(P15[d - 1], carrier=True), Arc(P13)],
                [Arc(P12[d - 1]), Arc(P13), Arc(P14), Arc(P16, make=lambda r: slot(r.job))],
                delay=lambda _: 0.001 * (2.5 + random.uniform(0.0, p.h_max))))

        return PetriNet([P1, P2, P3, P4, P5, P6, P7, P8, P9, P10, P11, *P12, P13, P14, *P15, P16], ts)

    def run(self, t_end, warmup=0.0, on_event=None):
        self.warmup = warmup
        self.net.run(t_end, warmup, on_event)
        return self.results()

    def results(self):
        p, t, P = self.p, self.net.t, self.net.place
        mean = lambda xs: statistics.fmean(xs) if xs else float("nan")
        r = {
            "completed": len(self.t_in_system),
            "time_in_system": mean(self.t_in_system),
            "time_in_system_max": max(self.t_in_system, default=float("nan")),
            "cpu_util": 1.0 - P("P5").mean(t) / p.n_cpu,
            "channel_util": 1.0 - P("P13").mean(t),
            "mem_used": p.memory_pages - P("P3").mean(t),
            "mem_queue": P("P2").mean(t),
            "mem_queue_max": P("P2").max,
            "mem_wait": mean(self.wait_mem),
            "mem_wait_max": max(self.wait_mem, default=float("nan")),
            "cpu_queue": P("P4").mean(t),
            "cpu_queue_max": P("P4").max,
            "cpu_wait": mean(self.wait_cpu),
            "io_queue": P("P11").mean(t),
            "io_wait": mean(self.wait_io),
        }
        for d in range(1, p.n_disks + 1):
            r[f"disk{d}_util"] = 1.0 - P(f"P12.{d}").mean(t)
        return r


def print_results(r, p):
    print(f"Виконано завдань: {r['completed']}")
    print(f"Загальний час виконання завдання: {r['time_in_system']:.2f} с (max {r['time_in_system_max']:.1f})")
    print(f"Завантаження процесорів: {r['cpu_util']:.3f}")
    for d in range(1, p.n_disks + 1):
        print(f"Завантаження диска {d}: {r[f'disk{d}_util']:.4f}")
    print(f"Завантаження каналу: {r['channel_util']:.4f}")
    print(f"Використання пам'яті: {r['mem_used']:.1f} з {p.memory_pages} сторінок")
    print(f"Черга до пам'яті: {r['mem_queue']:.2f} (max {r['mem_queue_max']}), "
          f"очікування {r['mem_wait']:.2f} с (max {r['mem_wait_max']:.1f})")
    print(f"Черга до процесора: {r['cpu_queue']:.2f} (max {r['cpu_queue_max']}), "
          f"очікування {r['cpu_wait']:.2f} с на завдання")
    print(f"Черга запитів В/В: {r['io_queue']:.4f}, очікування {r['io_wait'] * 1000:.2f} мс")


if __name__ == "__main__":
    params = Params()
    print_results(A16Model(params, seed=1).run(t_end=4 * 3600, warmup=1800), params)
