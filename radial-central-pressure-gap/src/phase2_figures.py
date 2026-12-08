"""Phase 2: figure of the confusable pair (dMAP 5 against 15 mmHg) with and without distal occlusion."""

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import model as m  # noqa: E402
from phase2_identifiability import OUT, operating_points, radial_occluded  # noqa: E402


def main():
    th0 = [t for fam, d, t in operating_points() if fam.startswith("A") and d == 5][0]
    th1 = np.load(os.path.join(OUT, "confused_wave_A_radial_1.3mm_5_15.npy"))
    fs = 500.0
    t = np.arange(int(fs * 60 / m.HR)) / fs
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for th, lab, ls in [(th0, f"case 1: dMAP {m.dmap(th0):.1f} mmHg", "-"),
                        (th1, f"case 2: dMAP {m.dmap(th1):.1f} mmHg", "--")]:
        ax[0].plot(t, m.aortic(th, fs=fs), ls, label=lab)
        ax[1].plot(t, m.radial(th, fs=fs), ls, label=lab)
        ax[2].plot(t, radial_occluded(th, fs=fs), ls, label=lab)
    ax[0].set_title("Aorta (not observed)")
    ax[1].set_title("Observed radial")
    ax[2].set_title("Radial with the hand occluded")
    for a in ax:
        a.set_xlabel("s")
        a.legend(fontsize=8)
    ax[0].set_ylabel("mmHg")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "confusable_pair.png"), dpi=130)


if __name__ == "__main__":
    main()
