import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

wavelength = 0.033
a = 0.12
b = 0.12

k = 2 * np.pi / wavelength

theta = np.linspace(0, 90, 90001)
rad = np.radians(theta)

uE = k * b / 2 * np.sin(rad)
uH = k * a / 2 * np.sin(rad)

factor = (1 + np.cos(rad)) / 2

FE = np.abs(factor * np.sinc(uE / np.pi))

FH = np.abs(factor * np.pi / 4 * (
    np.sinc(uH / np.pi - 0.5) +
    np.sinc(uH / np.pi + 0.5)
))

level = 0.707

def half_angle(F):
    i = np.where(F <= level)[0][0]

    return np.interp(
        level,
        F[i-1:i+1][::-1],
        theta[i-1:i+1][::-1]
    )


angle_E = half_angle(FE)
angle_H = half_angle(FH)

max_E = find_peaks(FE)[0]
max_H = find_peaks(FH)[0]

min_E = find_peaks(-FE)[0]
min_H = find_peaks(-FH)[0]

print("Варіант №9")
print(f"Довжина хвилі: {wavelength} м")
print(f"Хвильове число: {k:.3f} рад/м")

print(f"Ширина ДС E: {2 * angle_E:.2f}°")
print(f"Ширина ДС H: {2 * angle_H:.2f}°")

for name, F, maxima, minima in [
    ("E", FE, max_E, min_E),
    ("H", FH, max_H, min_H)
]:
    print(f"\nПлощина {name}")

    print("Нулі ДС:")
    for i in minima:
        print(f"{theta[i]:.2f}°")

    print("Максимуми бічних пелюсток:")
    for i in maxima:
        print(
            f"Кут: {theta[i]:.2f}°, "
            f"Амплітуда: {F[i]:.4f}, "
            f"Рівень: {20*np.log10(F[i]):.2f} дБ"
        )

plt.figure(figsize=(12, 7))

plt.plot(theta, FH, color="blue", label="FH")
plt.plot(theta, FE, color="red", label="FE")

plt.axhline(level, color="gray",
            linestyle="--", label="Рівень 0,707")

plt.vlines(angle_H, 0, level,
           color="blue", linestyle="--")
plt.vlines(angle_E, 0, level,
           color="red", linestyle="--")

plt.scatter(theta[max_H], FH[max_H], color="blue")
plt.scatter(theta[max_E], FE[max_E], color="red")

plt.scatter(theta[min_H], FH[min_H], color="blue", marker="x")
plt.scatter(theta[min_E], FE[min_E], color="red", marker="x")

plt.scatter(angle_H, level, color="blue")
plt.scatter(angle_E, level, color="red")

plt.xlabel("Кут θ, град")
plt.ylabel("Нормована ДС")
plt.title("Діаграми спрямованості рупорної антени")
plt.xlim(0, 90)
plt.ylim(0, 1.05)
plt.grid(True)
plt.legend()

plt.tight_layout()
plt.savefig("lab3_linear.png", dpi=300)

fig, ax = plt.subplots(
    figsize=(9, 8),
    subplot_kw={"projection": "polar"}
)

ax.plot(rad, FH, color="blue", label="FH")
ax.plot(-rad, FH, color="blue")

ax.plot(rad, FE, color="red", label="FE")
ax.plot(-rad, FE, color="red")

ax.plot(rad, np.full_like(rad, level),
        "--", color="gray", label="Рівень 0,707")
ax.plot(-rad, np.full_like(rad, level),
        "--", color="gray")

ax.set_theta_zero_location("N")
ax.set_theta_direction(-1)

ax.set_thetamin(-90)
ax.set_thetamax(90)
ax.set_ylim(0, 1.05)

ax.set_title("Полярна ДС рупорної антени")
ax.grid(True)
ax.legend(loc="lower center")

fig.savefig("lab3_polar.png", dpi=300,
            bbox_inches="tight")

plt.show()