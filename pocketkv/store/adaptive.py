"""Measure full decode costs and admit only reliable layer predictions."""
from statistics import median


class AdaptivePrefetch:
    def __init__(self):
        self.samples = {False: [], True: []}
        self.quality = {}
        self.enabled = None
        self.trials = 0
        self.used = 0

    def start(self, step):
        # Exclude cold cache filling. Alternate controls with three trial
        # steps, then occasionally refresh the on-demand baseline.
        if step == 0 or self.enabled is False:
            return False
        if self.enabled is None:
            return step % 2 == 0
        return step % 8 != 0

    def allowed(self, target):
        hits, issued = self.quality.get(target, (0, 0))
        return issued < 8 or hits / issued >= 0.6

    def feedback(self, target, hits, issued):
        h, n = self.quality.get(target, (0, 0))
        self.quality[target] = (h + hits, n + issued)

    def finish(self, step, active, elapsed):
        if not step or self.enabled is False:
            return
        self.used += int(active)
        data = self.samples[active]
        data.append(elapsed)
        del data[:-3]
        if all(len(v) == 3 for v in self.samples.values()):
            self.enabled = (median(self.samples[True]) < 0.98 * median(self.samples[False])
                            and any(self.allowed(layer) for layer in self.quality))
            self.trials += 1
