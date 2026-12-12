"""Fast paired bootstrap must agree with the original sklearn definition including ties."""
import numpy as np
from run_staged_moats import b2_metrics, bootstrap_metrics, b2_plan


if __name__ == "__main__":
    rng = np.random.default_rng(17)
    labels = np.arange(20) % 2
    scores = np.round(rng.normal(size=20), 1)
    scores[::4] = 0
    idx = rng.integers(0, 20, size=(40, 20))
    expected = [list(b2_metrics(labels[ii], scores[ii]).values()) for ii in idx]
    np.testing.assert_allclose(bootstrap_metrics(labels, scores, idx), expected, atol=1e-14, rtol=0)
    print("Bootstrap matches sklearn. Seed 17 stream", b2_plan(1158, 17)[-1])
