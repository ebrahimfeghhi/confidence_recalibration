"""Draw one trunk-pair mask per training blueprint."""

import random


class TrunkPairDrop:
    def __init__(self, probability, seed, rank):
        self.probability = probability
        self.rng = random.Random(((seed * 1_000_003) ^ 0x7D4B9C1) + 7919 * rank)
        self.units = 0
        self.dropped = 0

    def keep(self, training):
        if not training or not self.probability:
            return True
        self.units += 1
        keep = self.rng.random() >= self.probability
        self.dropped += not keep
        return keep

    def report(self, where):
        rate = self.dropped / self.units
        return (f"TRUNK PAIR DROP {where}: blueprint hidden on "
                f"{self.dropped:,}/{self.units:,} unit(s) = {rate:.4f} "
                f"(requested {self.probability:g})")
