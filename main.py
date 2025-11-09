import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import fsolve

# === ДАННЫЕ ===
R1 = 15e3
R2 = 20e3
R3 = 60e3  # берём положительное по модулю
C1 = 20e-12
C2 = 40e-12
C3 = 10e-12

# === КОЭФФИЦИЕНТЫ ===
c1 = C3 * (R2 + R3) + R1 * (C1 + C2)
c2 = R1 * (C1 + C2) * C3 * (R2 + R3)
K0 = (C1 * C2) / ((C1 + C2) * C3)


# === ФУНКЦИЯ МОДУЛЯ |K(jω)| ===
def K_abs(omega):
    num = omega ** 2 * C1 * C2 * R1 * (R2 + R3)
    den = np.sqrt((1 - omega ** 2 * c2) ** 2 + (omega * c1) ** 2)
    return num / den


# === УРАВНЕНИЕ ДЛЯ ωср ===
def equation(omega):
    return K_abs(omega) - K0 / np.sqrt(2)


# === ЧИСЛЕННОЕ РЕШЕНИЕ ===
omega_guess = 1 / np.sqrt(c2)  # начальное приближение (около ω0)
omega_cp = fsolve(equation, omega_guess)[0]

f_cp = omega_cp / (2 * np.pi)

print(f"c1 = {c1:.3e}, c2 = {c2:.3e}")
print(f"ω0 = {1 / np.sqrt(c2):.3e} рад/с")
print(f"ωср = {omega_cp:.3e} рад/с  => fср = {f_cp:.3e} Гц")

# === Частотная сетка ===
omega = np.logspace(3, 8, 1000)  # от 1e3 до 1e8 рад/с
K = [K_abs(w) for w in omega]
K_db = 20 * np.log10(K)  # перевод в децибелы

# === График ===
plt.figure()
plt.semilogx(omega/(2*np.pi), K_db)  # ось частоты в Гц
plt.axhline(20*np.log10(K0), color='gray', linestyle='--', label='K0')
plt.axhline(20*np.log10(K0/np.sqrt(2)), color='red', linestyle='--', label='K0/√2')
plt.axvline(f_cp, color='green', linestyle=':', label=f'fср = {f_cp:.2e} Гц')
plt.xlabel('Частота f, Гц')
plt.ylabel('|K(omega)|, дБ')
plt.title('Амплитудно-частотная характеристика ФВЧ')
plt.legend()
plt.grid(True, which='both', ls=':')
plt.show()
