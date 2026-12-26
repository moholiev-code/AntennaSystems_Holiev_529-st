
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import argrelextrema

variant = 2
frequencies = [400, 420, 440, 460, 480, 520, 540, 560, 580, 600, 620, 640, 630, 610, 600,
               590, 580, 570, 560, 550, 540, 530, 520, 510, 500]
elements = [6, 7, 8, 9, 12, 11, 10, 9, 8, 7, 6, 5, 12, 11, 10, 9, 8, 7, 6, 6, 7, 7, 8, 8, 9]

f_mhz = frequencies[variant - 1]
N = elements[variant - 1]
c = 299792458
lambd = c / (f_mhz * 10**6)
d = 0.25 * lambd
k = 2 * np.pi / lambd

theta = np.r_[0.0, np.arange(0.01, np.pi / 2, 0.00001), np.pi / 2]
steps = np.degrees(theta)
psi = k * d * (1 - np.cos(theta))

F_H = np.abs(np.sinc(N * psi / (2 * np.pi)) / np.sinc(psi / (2 * np.pi)))
F_1E = np.zeros_like(theta)
interior = np.abs(np.cos(theta)) > 1e-12
F_1E[interior] = np.abs(np.cos(np.pi / 2 * np.sin(theta[interior])) / np.cos(theta[interior]))
F_1E[-1] = 0.0  # границя ДС вібратора при θ=90°
F_E = F_1E * F_H

def half_power(F):
    ids = np.flatnonzero((F > 0.707) & (F < 0.708))
    if not len(ids):
        raise ValueError("Не знайдено рівень 0,707")
    return int(ids[-1])

i_h, i_e = half_power(F_H), half_power(F_E)
hp_h, hp_e = steps[i_h], steps[i_e]
width_h, width_e = 2 * hp_h, 2 * hp_e
max_h = argrelextrema(F_H, np.greater)[0]
max_e = argrelextrema(F_E, np.greater)[0]
# Аналітичні нулі множника системи: cos θ = 1 - 4m/N.
null_h = [float(np.degrees(np.arccos(1 - 4*m/N))) for m in range(1, N//4 + 1)]
null_e = sorted(set(null_h + [90.0]))

def db(x):
    return 20 * np.log10(x)

print(f"Варіант {variant}: f = {f_mhz} МГц; N = {N}")
print(f"λ = {lambd:.6f} м; dсер = {d:.6f} м; k = {k:.6f} рад/м")
print(f"Ширина головної пелюстки H = {width_h:.2f}°")
print(f"Ширина головної пелюстки E = {width_e:.2f}°")
print("Нулі H:", ", ".join(f"{v:.2f}°" for v in null_h))
print("Нулі E:", ", ".join(f"{v:.2f}°" for v in null_e))
for plane, F, maxima in [("H", F_H, max_h), ("E", F_E, max_e)]:
    for j in maxima:
        print(f"Максимум бічної пелюстки {plane}: θ = {steps[j]:.2f}°, F = {F[j]:.6f}, L = {db(F[j]):.2f} дБ")

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
blue = "#175ca6"
red = "#bf3f35"
gray = "#777777"
out = Path(__file__).resolve().parent
fig, ax = plt.subplots(figsize=(9.0, 5.5), layout="constrained")
ax.plot(steps, F_1E, color=gray, ls="--", lw=1.25, label=r"$F_{1E}(\theta)$")
ax.plot(steps, F_H, color=blue, lw=2.0, label=r"$|F_H(\theta)|$")
ax.plot(steps, F_E, color=red, lw=2.0, label=r"$|F_E(\theta)|$")
ax.axhline(.707, color="#555555", lw=1.0, ls=":", label="Рівень 0,707")
for hp, index, F, col, txt, off in [
    (hp_h, i_h, F_H, blue, "H", (10, 22)),
    (hp_e, i_e, F_E, red, "E", (-80, -24)),
]:
    ax.vlines(hp, 0, F[index], color=col, lw=.9, ls=":")
    ax.scatter(hp, F[index], color=col, s=36, zorder=6)
    ax.annotate(f"{txt}: {hp:.2f}°", (hp, F[index]), xytext=off,
                textcoords="offset points", color=col, fontsize=10,
                bbox=dict(boxstyle="square,pad=.15", fc="white", ec="none", alpha=.88),
                arrowprops=dict(arrowstyle="->", color=col, lw=.8))
for plane, F, maxima, col, off in [("H", F_H, max_h, blue, (-55, 22)), ("E", F_E, max_e, red, (-95, 40))]:
    for j in maxima:
        x, y = steps[j], F[j]
        ax.scatter(x, y, color=col, marker="D", s=35, zorder=6)
        ax.vlines(x, 0, y, colors=col, linestyles=":", lw=.8)
        ax.annotate(f"{plane}: {x:.2f}°, {y:.4f}", (x, y), xytext=off,
                    textcoords="offset points", color=col, fontsize=9.5,
                    bbox=dict(boxstyle="square,pad=.15", fc="white", ec="none", alpha=.88),
                    arrowprops=dict(arrowstyle="->", color=col, lw=.8))
for z in null_h:
    ax.scatter(z, 0, marker="o", facecolors="white", edgecolors="black", zorder=7, s=40)
    ax.annotate(f"Нуль H, E: {z:.2f}°", (z,0), xytext=(-105,25),
                textcoords="offset points", fontsize=9.5,
                bbox=dict(boxstyle="square,pad=.15", fc="white", ec="none", alpha=.88),
                arrowprops=dict(arrowstyle="->", lw=.8))
ax.scatter(90, 0, marker="o", facecolors="white", edgecolors=red, zorder=7, s=40)
ax.annotate("Нуль E: 90°", (90,0), xytext=(-65,12), textcoords="offset points",
            color=red, fontsize=9.5, arrowprops=dict(arrowstyle="->", color=red, lw=.8))
ax.set(xlim=(0,91), ylim=(-.018,1.04), xlabel="Кут θ, градуси", ylabel="Нормована амплітуда",
       title=f"Нормовані ДС директорної антени — варіант {variant}, f = {f_mhz} МГц, N = {N}")
ax.set_xticks(np.arange(0,91,10))
ax.set_yticks(np.arange(0,1.01,.1))
ax.grid(True, ls=":", color="#9b9b9b", alpha=.7)
ax.legend(loc="upper right", framealpha=.96, fontsize=10)
fig.savefig(out / "DS_variant_2_linear.png", dpi=300)

fig2, ax = plt.subplots(figsize=(9.0,5.1), subplot_kw={"projection":"polar"})
fig2.subplots_adjust(left=.04,right=.96,top=.94,bottom=.16)
ax.set_theta_zero_location("N")
ax.set_theta_direction(-1)
ax.set_thetamin(-90); ax.set_thetamax(90)
ax.set_thetagrids(np.arange(-90,91,15))
ax.set_ylim(0,1.04)
ax.set_rticks([.2,.4,.6,.8,1.0])
ax.set_rlabel_position(12)
for F, col, label in [(F_H,blue,r"$|F_H(\theta)|$"),(F_E,red,r"$|F_E(\theta)|$")]:
    ax.plot(theta, F, color=col, lw=2, label=label)
    ax.plot(-theta, F, color=col, lw=2)
arc = np.linspace(-np.pi/2,np.pi/2,721)
ax.plot(arc,np.full_like(arc,.707),color="#555555",ls=":",lw=1.1,label="Рівень 0,707")
for idx, F, col in [(i_h,F_H,blue),(i_e,F_E,red)]:
    ax.scatter([theta[idx],-theta[idx]], [F[idx],F[idx]],color=col,s=30,zorder=6)
for maxima, F, col in [(max_h,F_H,blue),(max_e,F_E,red)]:
    for j in maxima:
        ax.scatter([theta[j],-theta[j]],[F[j],F[j]],color=col,marker="D",s=28,zorder=6)
for j,z in enumerate(null_h):
    rad=np.radians(z)
    ax.plot([rad,rad],[0,1],color=gray,ls="--",lw=.9,label=f"Нулі H, E: ±{z:.2f}°" if j==0 else None)
    ax.plot([-rad,-rad],[0,1],color=gray,ls="--",lw=.9)
for sign in [-1,1]:
    ax.plot([sign*np.pi/2,sign*np.pi/2],[0,0.48],color=red,ls=":",lw=1.3,
            label="Нулі E: ±90°" if sign==1 else None)
ax.grid(True, linestyle=":", alpha=.7)
fig2.suptitle(f"Полярні ДС — варіант {variant}, f = {f_mhz} МГц, N = {N}\nШирина головної пелюстки H: {width_h:.2f}°; E: {width_e:.2f}°",y=.98,fontsize=12)
handles, labels = ax.get_legend_handles_labels()
fig2.legend(handles,labels,loc="lower center",bbox_to_anchor=(.5,.025),ncol=3,fontsize=9.5,frameon=False)
fig2.savefig(out / "DS_variant_2_polar.png",dpi=300)
plt.show()
