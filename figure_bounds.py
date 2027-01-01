"""Figure of the lower bounds on beta. Run sharp_crack.py and crack_direction.py first. Needs pdflatex."""
import matplotlib
matplotlib.use("pgf")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"pgf.texsystem": "pdflatex", "pgf.rcfonts": False, "font.family": "serif", "font.size": 9,
                     "pgf.preamble": r"\usepackage[sc]{mathpazo}\usepackage{amsmath}", "axes.linewidth": 0.9,
                     "xtick.direction": "in", "ytick.direction": "in", "legend.frameon": False})
BLUE, RED, GREY = "#1F3A60", "#9a3b3b", "#7a8591"
a, along, across, _ = np.loadtxt("data/sharp_crack_90_tested.csv", delimiter=",", skiprows=1).T
fig, (p, q) = plt.subplots(1, 2, figsize=(6.2, 2.6))

p.semilogx(a, along, color=BLUE, lw=1.8, label="Split along the fibres")
for beta, style, shift in ((8, ":", 5), (125, "--", -19), (226, "-", 5), (3000, "-.", 5)):
    u = across * (1 + beta)**0.25
    p.semilogx(a, u, ls=style, color=RED, lw=1.1, label="Crack across the fibres" if beta == 226 else None)
    p.text(0.023, u[0] + shift, rf"$\beta={beta}$", fontsize=8, color=RED)
p.set(ylim=(0, 285), xlim=(0.02, 4), xticks=[0.02, 0.1, 1, 4], xticklabels=["0.02", "0.1", "1", "4"])
p.minorticks_off()
p.set_xlabel(r"Length of each crack $a$ (mm)")
p.set_ylabel(r"Edge displacement ($\mu$m)")
p.set_title("(a)", fontsize=9)
p.legend(loc="upper right", fontsize=8, borderaxespad=0.2, bbox_to_anchor=(1, 0.72))

theta = np.array([30, 45, 60, 90])
tested, calculated = [7, 19, 43, 226], [11, 29, 73, 229]
q.set_yscale("log")
q.vlines(theta, tested, 2e4, color=BLUE, lw=7, alpha=0.18)
q.plot(theta, tested, "_", color=BLUE, ms=14, mew=2, label="Tested ply")
q.plot(theta, calculated, "o", color=GREY, ms=4, mfc="white", label="Plate of the calculations")
for t, b in zip(theta, tested):
    q.text(t + 5, b * 0.97, str(b), fontsize=8, va="top", color=BLUE)
for beta, style in ((8, ":"), (3000, "-.")):
    q.axhline(beta, color=RED, ls=style, lw=1.1)
q.text(105, 8 * 0.8, r"$\beta=8$", fontsize=8, color=RED, va="top", ha="right")
q.text(21, 3000 * 1.25, r"$\beta=3000$", fontsize=8, color=RED, va="bottom")
q.set(xlim=(20, 106), ylim=(0.5, 2e4), xticks=theta)
q.set_xlabel(r"Fibre angle $\theta$ (degrees)")
q.set_ylabel(r"$\beta$ admitted by the test")
q.set_title("(b)", fontsize=9)
q.legend(loc="lower left", fontsize=8, borderaxespad=0.2, handletextpad=0.3)
fig.tight_layout(w_pad=2)
fig.savefig("beta_bounds.pdf")
