import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint

# Параметры модели
a = 0.4   # рождаемость жертв
b = 0.02  # эффективность охоты
c = 0.3   # смертность хищников
d = 0.01  # эффективность преобразования

# Система дифференциальных уравнений
def system(state, t):
    x, y = state  # x - жертвы, y - хищники
    dxdt = a*x - b*x*y
    dydt = -c*y + d*x*y
    return [dxdt, dydt]

# Временной интервал
t = np.linspace(0, 100, 1000)

# ========== Эксперимент 1. Базовый сценарий ==========
x0, y0 = 40, 9
sol1 = odeint(system, [x0, y0], t)
x1, y1 = sol1[:, 0], sol1[:, 1]

# Равновесная точка
x_eq = c/d
y_eq = a/b

# Амплитуды и период (приблизительно)
x_amp = (np.max(x1) - np.min(x1)) / 2
y_amp = (np.max(y1) - np.min(y1)) / 2

print("=" * 50)
print("Эксперимент 1. Базовый сценарий")
print(f"Равновесная точка: жертвы = {x_eq:.1f}, хищники = {y_eq:.1f}")
print(f"Амплитуда колебаний жертв: {x_amp:.1f}")
print(f"Амплитуда колебаний хищников: {y_amp:.1f}")
print(f"Максимум жертв: {np.max(x1):.1f}, минимум: {np.min(x1):.1f}")
print(f"Максимум хищников: {np.max(y1):.1f}, минимум: {np.min(y1):.1f}")

# ========== Эксперимент 2. Увеличенная рождаемость (a = 0.7) ==========
a2 = 0.7
def system2(state, t):
    x, y = state
    dxdt = a2*x - b*x*y
    dydt = -c*y + d*x*y
    return [dxdt, dydt]

sol2 = odeint(system2, [x0, y0], t)
x2 = sol2[:, 0]

print("\n" + "=" * 50)
print("Эксперимент 2. Рождаемость жертв увеличена (a = 0.7)")
print(f"Средняя численность жертв: {np.mean(x2):.1f} (было {np.mean(x1):.1f})")

# ========== Эксперимент 3. Заниженные хищники ==========
x0_3, y0_3 = 40, 2
sol3 = odeint(system, [x0_3, y0_3], t)
x3 = sol3[:, 0]

print("\n" + "=" * 50)
print("Эксперимент 3. Заниженные хищники (y0 = 2)")
print(f"Пик взрывного роста жертв: {np.max(x3):.1f}")
print(f"После выхода на режим: ~{np.mean(x3[-200:]):.1f}")

# ========== Построение графиков ==========
plt.figure(figsize=(14, 10))

# Рис. 1: Динамика во времени (базовый)
plt.subplot(2, 2, 1)
plt.plot(t, x1, 'g-', label='Жертвы', linewidth=2)
plt.plot(t, y1, 'r-', label='Хищники', linewidth=2)
plt.xlabel('Время')
plt.ylabel('Численность')
plt.title('Рис. 1. Динамика популяций (базовый сценарий)')
plt.legend()
plt.grid(True, alpha=0.3)

# Рис. 2: Фазовый портрет
plt.subplot(2, 2, 2)
plt.plot(x1, y1, 'b-', linewidth=1.5)
plt.plot(x1[0], y1[0], 'go', markersize=8, label='Старт')
plt.plot(x_eq, y_eq, 'ro', markersize=8, label='Равновесие')
plt.xlabel('Жертвы')
plt.ylabel('Хищники')
plt.title('Рис. 2. Фазовый портрет системы')
plt.legend()
plt.grid(True, alpha=0.3)

# Рис. 3: Сравнение жертв при разных a
plt.subplot(2, 2, 3)
plt.plot(t, x1, 'g-', label='a = 0,4 (базовый)', linewidth=2)
plt.plot(t, x2, 'orange', label='a = 0,7 (увеличенный)', linewidth=2)
plt.xlabel('Время')
plt.ylabel('Численность жертв')
plt.title('Рис. 3. Влияние рождаемости на динамику жертв')
plt.legend()
plt.grid(True, alpha=0.3)

# Рис. 4: Сравнение сценариев старта
plt.subplot(2, 2, 4)
plt.plot(t, x1, 'g-', label='y₀ = 9 (базовый)', linewidth=2)
plt.plot(t, x3, 'purple', label='y₀ = 2 (заниженный)', linewidth=2)
plt.xlabel('Время')
plt.ylabel('Численность жертв')
plt.title('Рис. 4. Влияние начальной численности хищников')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('results.png', dpi=150)
plt.show()

print("\nГрафики сохранены в файл 'results.png'")