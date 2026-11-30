import bisect
import itertools
import random

INF = float("inf")
EPS = 1e-9


class Token:
    _seq = itertools.count()

    def __init__(self, kind, **attrs):
        self.seq = next(Token._seq)
        self.kind = kind
        self.__dict__.update(attrs)

    def __repr__(self):
        return f"{self.kind}#{self.seq}"


class Place:
    def __init__(self, name, tokens=0, order=None):
        self.name = name
        self.order = order
        self.tokens = [None] * tokens
        self.reset_stats(0.0)

    @property
    def marking(self):
        return len(self.tokens)

    def add(self, tok=None, k=1):
        for _ in range(k):
            if tok is not None and self.order is not None:
                bisect.insort(self.tokens, tok, key=lambda x: (self.order(x), x.seq))
            else:
                self.tokens.append(tok)
        self.max = max(self.max, self.marking)

    def remove(self, tok):
        self.tokens.remove(tok)

    def remove_plain(self, k):
        del self.tokens[:k]

    def reset_stats(self, t):
        self.area = 0.0
        self.t0 = t
        self.max = self.marking

    def mean(self, t):
        return self.area / (t - self.t0) if t > self.t0 else self.marking


class Arc:
    def __init__(self, place, weight=1, carrier=False, make=None, info=False, own=False):
        self.place = place
        self.weight = weight
        self.carrier = carrier
        self.make = make
        self.info = info
        self.own = own

    def available(self, tok):
        if self.own:
            return sum(1 for x in self.place.tokens if x is not None and x.owner is tok)
        return self.place.marking

    def w(self, tok):
        return self.weight(tok) if callable(self.weight) else self.weight


class Transition:
    def __init__(self, name, inputs, outputs, delay=0.0, guard=None, priority=0,
                 prob=1.0, head_only=False, on_enter=None, on_exit=None):
        self.name = name
        self.inputs = inputs
        self.outputs = outputs
        self.delay = delay
        self.guard = guard
        self.priority = priority
        self.prob = prob
        self.head_only = head_only
        self.on_enter = on_enter
        self.on_exit = on_exit
        self.channels = []
        self.carrier = next((a for a in inputs if a.carrier), None)

    def _fits(self, tok):
        if self.guard is not None and not self.guard(tok):
            return False
        return all(a.available(tok) >= a.w(tok) for a in self.inputs if a is not self.carrier)

    def binding(self):
        if self.carrier is None:
            return (True, None) if self._fits(None) else (False, None)
        queue = self.carrier.place.tokens
        for tok in queue[:1] if self.head_only else queue:
            if self._fits(tok):
                return True, tok
        return False, None

    def enter(self, t, tok):
        for a in self.inputs:
            if a.info:
                continue
            if a is self.carrier:
                a.place.remove(tok)
            elif a.own:
                owned = [x for x in a.place.tokens if x is not None and x.owner is tok][:a.w(tok)]
                for x in owned:
                    a.place.remove(x)
            else:
                a.place.remove_plain(a.w(tok))
        if self.on_enter:
            self.on_enter(tok, t)
        d = self.delay(tok) if callable(self.delay) else self.delay
        self.channels.append((t + d, tok))

    def next_time(self):
        return min((c[0] for c in self.channels), default=INF)

    def exit(self, t):
        done = [c[1] for c in self.channels if c[0] <= t + EPS]
        self.channels = [c for c in self.channels if c[0] > t + EPS]
        for tok in done:
            if self.on_exit:
                self.on_exit(tok, t)
            for a in self.outputs:
                if a.carrier:
                    a.place.add(tok)
                elif a.make is not None:
                    for _ in range(a.w(tok)):
                        a.place.add(a.make(tok))
                else:
                    a.place.add(None, a.w(tok))
        return done


class PetriNet:
    def __init__(self, places, transitions):
        self.places = places
        self.transitions = transitions
        self.t = 0.0
        self.trace = None

    def place(self, name):
        return next(p for p in self.places if p.name == name)

    def _accumulate(self, dt):
        for p in self.places:
            p.area += p.marking * dt

    def _exits(self):
        ready = [tr for tr in self.transitions if tr.next_time() <= self.t + EPS]
        random.shuffle(ready)
        for tr in ready:
            for tok in tr.exit(self.t):
                if self.trace:
                    self.trace(self.t, "вихід", tr, tok)

    def _entries(self):
        while True:
            enabled = []
            for tr in self.transitions:
                ok, tok = tr.binding()
                if ok:
                    enabled.append((tr, tok))
            if not enabled:
                return
            top = max(tr.priority for tr, _ in enabled)
            group = [e for e in enabled if e[0].priority == top]
            tr, tok = random.choices(group, weights=[e[0].prob for e in group])[0]
            tr.enter(self.t, tok)
            if self.trace:
                self.trace(self.t, "вхід", tr, tok)

    def run(self, t_end, warmup=0.0, on_event=None):
        warm = warmup <= 0
        self._entries()
        while True:
            t_next = min(tr.next_time() for tr in self.transitions)
            if not warm and t_next >= warmup:
                self._accumulate(warmup - self.t)
                self.t = warmup
                for p in self.places:
                    p.reset_stats(self.t)
                warm = True
            if t_next > t_end:
                self._accumulate(t_end - self.t)
                self.t = t_end
                return
            self._accumulate(t_next - self.t)
            self.t = t_next
            self._exits()
            self._entries()
            if on_event:
                on_event(self.t)
