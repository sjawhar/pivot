# Preserve the historical interval for comparator negative controls.
import random
import statistics

_BOOTSTRAP_RESAMPLES = 10_000
_BOOTSTRAP_SEED = 0


# Executable statements and constants as in ratio_interval of e1d6d49:benchmarks/compare.py.
# Only the docstring differs.
def ratio_interval(base: list[float], head: list[float]) -> tuple[float, float]:
    """Paired bootstrap 95% interval of the median per-rep ratio head[i] / base[i].

    run.py runs base and head one after the other within each rep. The two runs of rep i are close
    in time but not simultaneous, so they can encounter different machine states. Each resample
    draws reps with replacement and takes the median of their ratios, so a few fast or slow head
    reps move one ratio each rather than moving the head's median from one cluster of a bimodal
    job to another.
    """
    ratios = [h / b for b, h in zip(base, head, strict=True)]
    rng = random.Random(_BOOTSTRAP_SEED)
    n = len(ratios)
    medians = sorted(
        statistics.median(ratios[rng.randrange(n)] for _ in range(n))
        for _ in range(_BOOTSTRAP_RESAMPLES)
    )
    return medians[int(0.025 * _BOOTSTRAP_RESAMPLES)], medians[
        int(0.975 * _BOOTSTRAP_RESAMPLES) - 1
    ]
