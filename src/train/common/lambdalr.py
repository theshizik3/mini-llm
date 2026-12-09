import math


def make_lambdalr_fn(min_rate, warmup, training):
    def lambdalr(step):
        if step < warmup:
            return step / warmup
        else:
            cos = math.cos(math.pi * min((step - warmup) / (training - warmup), 1))
            return min_rate + 0.5 * (1 - min_rate) * (1 + cos)
    return lambdalr
