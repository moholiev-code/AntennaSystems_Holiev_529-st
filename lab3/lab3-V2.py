from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq, minimize_scalar
from scipy.signal import find_peaks

VARIANT = 2
LEVEL = 0.707
theta = np.linspace(0.0, 90.0, 90001)
out = Path(__file__).resolve().parent

wavelength = 0.026
a = 0.11
b = 0.11
k = 2 * np.pi / wavelength
lab = "lab3"
antenna = "рупорної антени"


def FE(angle):
    t = np.radians(angle)
    u = k * b / 2 * np.sin(t)
    return np.abs((1 + np.cos(t)) / 2 * np.sinc(u / np.pi))


def FH(angle):
    t = np.radians(angle)
    u = k * a / 2 * np.sin(t)
    factor = np.pi / 4 * (np.sinc(u / np.pi - .5) +
                          np.sinc(u / np.pi + .5))
    return np.abs((1 + np.cos(t)) / 2 * factor)


null_E = np.array([np.degrees(np.arcsin(m * wavelength / b))
                   for m in range(1, 100) if m * wavelength / b <= 1])
null_H = np.array([np.degrees(np.arcsin((2*m + 1) * wavelength / (2*a)))
                   for m in range(1, 100)
                   if (2*m + 1) * wavelength / (2*a) <= 1])
print(f"Варіант {VARIANT}: λ = {wavelength*100:.1f} см; "
      f"розкрив = {a*100:.0f} × {b*100:.0f} см")
print(f"k = {k:.6f} рад/м")


def analyze(F, zeros):
    values = F(theta)
    i = np.flatnonzero(values <= LEVEL)[0]
    half = brentq(lambda x: float(F(x) - LEVEL), theta[i-1], theta[i])
    peaks = []
    for i in find_peaks(values)[0]:
        x = minimize_scalar(lambda t: -float(F(t)),
                            bounds=(theta[i-1], theta[i+1]),
                            method="bounded").x
        peaks.append((x, float(F(x))))
    return {"half": half, "width": 2*half, "zeros": zeros,
            "peaks": np.asarray(peaks).reshape(-1, 2)}


results = {"H": analyze(FH, null_H), "E": analyze(FE, null_E)}
for name, result in results.items():
    print(f"\nПлощина {name}: кут половинної потужності "
          f"{result['half']:.4f}°, ширина {result['width']:.2f}°")
    print("Нулі ДС:", ", ".join(f"{x:.2f}°" for x in result["zeros"]))
    print("Максимуми бічних пелюсток: кут, амплітуда, рівень")
    for angle, amplitude in result["peaks"]:
        print(f"{angle:.2f}°; {amplitude:.4f}; "
              f"{20*np.log10(amplitude):.2f} дБ")

plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans"})
blue, red = "#215C9E", "#C44528"
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(theta, FH(theta), lw=2.1, color=blue, label=r"$F_H(\theta)$")
ax.plot(theta, FE(theta), lw=2.1, color=red, label=r"$F_E(\theta)$")
ax.axhline(LEVEL, color="0.5", linestyle="--", lw=1.4, label="Рівень 0,707")
for name, color in [("H", blue), ("E", red)]:
    r = results[name]
    ax.vlines(r["half"], 0, LEVEL, linestyle="--", color=color, alpha=.75)
    ax.scatter(r["half"], LEVEL, c=color, s=38, zorder=4)
    ax.scatter(r["zeros"], np.zeros(len(r["zeros"])), marker="x",
               c=color, s=44, zorder=5, clip_on=False)
    if len(r["peaks"]):
        ax.scatter(r["peaks"][:, 0], r["peaks"][:, 1],
                   marker="^", c=color, s=36, zorder=4)
    offset = (13, 18) if name == "H" else (37, -28)
    ax.annotate(f"{name}: {r['half']:.2f}°", (r["half"], LEVEL),
                xytext=offset, textcoords="offset points", color=color,
                arrowprops={"arrowstyle": "-", "color": color, "lw": .8})
ax.set(xlim=(0, 90), ylim=(-.025, 1.05), xlabel="Кут θ, град",
       ylabel="Нормована ДС",
       title=f"Діаграми спрямованості {antenna}, варіант 2")
ax.set_xticks(np.arange(0, 91, 10))
ax.grid(alpha=.3)
ax.legend(loc="upper right")
fig.tight_layout()
fig.savefig(out / f"{lab}_variant2_linear.png", dpi=300)

fig2, ax = plt.subplots(figsize=(10, 6), subplot_kw={"projection": "polar"})
angles = np.linspace(-90, 90, 180001)
ax.plot(np.radians(angles), FH(np.abs(angles)), lw=2.1,
        color=blue, label=r"$F_H(\theta)$")
ax.plot(np.radians(angles), FE(np.abs(angles)), lw=2.1,
        color=red, label=r"$F_E(\theta)$")
ax.plot(np.radians(angles), np.full_like(angles, LEVEL), "--",
        color="0.5", lw=1.4, label="Рівень 0,707")
for name, color in [("H", blue), ("E", red)]:
    r = results[name]
    ax.scatter(np.radians([-r["half"], r["half"]]), [LEVEL, LEVEL],
               s=30, color=color, zorder=4)
    for angle, amplitude in r["peaks"]:
        ax.scatter(np.radians([-angle, angle]), [amplitude, amplitude],
                   color=color, marker="^", s=28, zorder=4)
ax.set_theta_zero_location("N")
ax.set_theta_direction(-1)
ax.set_thetamin(-90)
ax.set_thetamax(90)
ax.set_xticks(np.radians(np.arange(-90, 91, 15)))
ax.set_ylim(0, 1.05)
ax.set_rticks([.2, .4, .6, .8, 1.0])
ax.set_rlabel_position(90)
fig2.suptitle(f"Полярні ДС {antenna}, варіант 2", y=.96)
fig2.legend(loc="lower center", bbox_to_anchor=(.5, .015), ncol=3, fontsize=10)
ax.set_position([.065, -.25, .87, 1.45])
fig2.savefig(out / f"{lab}_variant2_polar.png", dpi=300)
plt.show()
