# Early exercise premium of an American put: binomial (Cox-Ross-Rubinstein) price with and without early exercise, 7 days, 4% interest.
import numpy as np


def put(S, K, T, r, vol, american, n=4000):
    dt = T / n
    u = np.exp(vol * np.sqrt(dt))
    d = 1 / u
    p = (np.exp(r * dt) - d) / (u - d)
    disc = np.exp(-r * dt)
    V = np.maximum(K - S * u ** np.arange(n, -n - 1, -2.0), 0)
    for i in range(n - 1, -1, -1):
        V = disc * (p * V[:-1] + (1 - p) * V[1:])
        if american:
            V = np.maximum(V, K - S * u ** np.arange(i, -i - 1, -2.0))
    return V[0]


for name, S, K, vol in (
    ("SPY at the money", 680, 680, 0.20),
    ("SPY put 5% out of the money", 680, 646, 0.20),
    ("AAPL at the money", 269, 269, 0.28),
):
    a, e = put(S, K, 7 / 365, 0.04, vol, True), put(S, K, 7 / 365, 0.04, vol, False)
    print(f"{name}: American {a:.3f}, European {e:.3f}, premium {a - e:.4f} ({100 * (a / e - 1):.2f}%)")
