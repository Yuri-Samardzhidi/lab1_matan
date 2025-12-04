import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

# ОБЩИЕ ФУНКЦИИ

def logistic_map(x, r):
    """Логистическое отображение"""
    return r * x * (1 - x)

def custom_map(x, r):
    """Твое отображение (вариант N=2)"""
    return r * x * (1 - x)**2

# EASY LEVEL

def easy_level():
    """Выполнение заданий Easy level"""
    print("=== EASY LEVEL ===")
    
    # 1. Демонстрация влияния r на логистическое отображение
    x = np.linspace(0, 1, 500)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Логистическое отображение для разных r
    ax1 = axes[0]
    for r in [0.5, 1.0, 2.0, 3.0, 3.5]:
        ax1.plot(x, logistic_map(x, r), label=f'r={r}')
    ax1.plot(x, x, 'k--', alpha=0.5)
    ax1.set_title('Логистическое отображение: $x_n = r x_{n-1}(1-x_{n-1})$')
    ax1.set_xlabel('$x_{n-1}$')
    ax1.set_ylabel('$x_n$')
    ax1.legend()
    ax1.grid()
    
    # отоброжение для разных r
    ax2 = axes[1]
    for r in [0.5, 2.0, 4.0, 6.0]:
        ax2.plot(x, custom_map(x, r), label=f'r={r}')
    ax2.plot(x, x, 'k--', alpha=0.5)
    ax2.set_title('$x_n = r x_{n-1}(1-x_{n-1})^2$')
    ax2.set_xlabel('$x_{n-1}$')
    ax2.set_ylabel('$x_n$')
    ax2.legend()
    ax2.grid()
    
    plt.tight_layout()
    plt.savefig('easy_plots.png', dpi=300)
    plt.show()
    
    print("✓ Графики построены и сохранены в 'easy_plots.png'")
    
    # 2. Проверка ограниченности для r ∈ [0,1]
    print("\n2. Проверка ограниченности для r ∈ [0,1]:")
    r_test = 0.7
    x_vals = [0.3]
    for i in range(20):
        x_vals.append(logistic_map(x_vals[-1], r_test))
    print(f"   При r={r_test}, x0=0.3:")
    print(f"   Минимальное значение: {min(x_vals):.6f}")
    print(f"   Максимальное значение: {max(x_vals):.6f}")
    print(f"   Все значения в (0,1): {all(0 < x < 1 for x in x_vals)}")

# ================== NORMAL LEVEL ==================

def find_fixed_points(f, r):
    """Находит неподвижные точки отображения f"""
    # x = f(x) => x - f(x) = 0
    # Для логистического: x = r*x*(1-x) => x*(1 - r*(1-x)) = 0
    if f.__name__ == 'logistic_map':
        points = [0]
        if r > 1:
            points.append(1 - 1/r)
        return points
    elif f.__name__ == 'custom_map':
        points = [0]
        # x = r*x*(1-x)^2 => x*(1 - r*(1-x)^2) = 0
        # Ненулевая точка: 1 = r*(1-x)^2
        if r > 0:
            # (1-x) = ±1/√r, но x∈[0,1]
            x_candidate = 1 - 1/np.sqrt(r)
            if 0 <= x_candidate <= 1:
                points.append(x_candidate)
        return points

def normal_level():
    """Выполнение заданий Normal level"""
    print("\n\n=== NORMAL LEVEL ===")
    
    # 1. Неподвижные точки логистического отображения
    print("\n1. Неподвижные точки логистического отображения:")
    r_values = [0.5, 1.5, 2.5, 3.5]
    for r in r_values:
        points = find_fixed_points(logistic_map, r)
        print(f"   r={r}: {points}")
    
    # 2. Монотонность при r ∈ (0,1]
    print("\n2. Исследование монотонности при r ∈ (0,1]:")
    r = 0.7
    x0 = 0.5
    n = 20
    x_vals = [x0]
    for i in range(n):
        x_vals.append(logistic_map(x_vals[-1], r))
    
    # Проверка монотонности
    decreasing = all(x_vals[i] > x_vals[i+1] for i in range(len(x_vals)-1))
    print(f"   При r={r}, x0={x0}:")
    print(f"   Последовательность монотонно убывает: {decreasing}")
    print(f"   Предел (последние 5 значений): {np.mean(x_vals[-5:]):.6f}")
    
    # График сходимости
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    ax1 = axes[0]
    ax1.plot(range(len(x_vals)), x_vals, 'o-', linewidth=2, markersize=4)
    ax1.axhline(y=0, color='r', linestyle='--', alpha=0.5, label='Неподвижная точка x*=0')
    ax1.set_title(f'Сходимость к 0 при r={r}')
    ax1.set_xlabel('n')
    ax1.set_ylabel('$x_n$')
    ax1.legend()
    ax1.grid()
    
    # 3. Исследование подпоследовательностей при r ∈ (2,3)
    print("\n3. Исследование подпоследовательностей при r ∈ (2,3):")
    r = 2.5
    x0 = 0.2
    n = 30
    x_vals = [x0]
    for i in range(n):
        x_vals.append(logistic_map(x_vals[-1], r))
    
    x_star = 1 - 1/r  # Ненулевая неподвижная точка
    even_seq = x_vals[::2]  # x_{2n}
    odd_seq = x_vals[1::2]   # x_{2n+1}
    
    even_mono = all(even_seq[i] > even_seq[i+1] for i in range(len(even_seq)-1))
    odd_mono = all(odd_seq[i] < odd_seq[i+1] for i in range(len(odd_seq)-1))
    
    print(f"   При r={r}, x*={x_star:.4f}:")
    print(f"   x_0={x0:.4f}, x*={x_star:.4f}")
    print(f"   Подпоследовательность x_{{2n}} монотонно убывает: {even_mono}")
    print(f"   Подпоследовательность x_{{2n+1}} монотонно возрастает: {odd_mono}")
    
    # График подпоследовательностей
    ax2 = axes[1]
    iterations = list(range(len(x_vals)))
    ax2.plot(iterations[::2], even_seq, 'bo-', label='$x_{2n}$', linewidth=2, markersize=6)
    ax2.plot(iterations[1::2], odd_seq, 'ro-', label='$x_{2n+1}$', linewidth=2, markersize=6)
    ax2.axhline(y=x_star, color='g', linestyle='--', alpha=0.7, label=f'$x^*$={x_star:.3f}')
    ax2.set_title(f'Подпоследовательности при r={r}')
    ax2.set_xlabel('n')
    ax2.set_ylabel('$x_n$')
    ax2.legend()
    ax2.grid()
    
    plt.tight_layout()
    plt.savefig('normal_plots.png', dpi=300)
    plt.show()
    
    # 4. Анализ твоего отображения
    print("\n4. Анализ твоего отображения g(x):")
    
    # Неподвижные точки
    r_test = 2.0
    points = find_fixed_points(custom_map, r_test)
    print(f"   При r={r_test} неподвижные точки: {points}")
    
    # Сходимость к 0
    print("   Исследование сходимости к 0:")
    r_values = [0.5, 1.0, 1.5]
    for r_val in r_values:
        x0 = 0.5
        seq = [x0]
        for _ in range(50):
            seq.append(custom_map(seq[-1], r_val))
        limit_approx = np.mean(seq[-10:])
        print(f"     r={r_val}: предел ≈ {limit_approx:.6f}")

# ================== HARD LEVEL ==================

def cobweb(f, x0, r, n_iter=50, ax=None):
    """Построение лестницы Ламерея (паутинной диаграммы)"""
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 8))
    
    x = np.linspace(0, 1, 1000)
    ax.plot(x, f(x, r), 'b-', linewidth=2, label=f'$f(x)$')
    ax.plot(x, x, 'k--', alpha=0.5, label='$y=x$')
    
    # Итерации
    x_vals = [x0]
    y_vals = [0]
    
    for i in range(n_iter):
        # Вертикаль: от (x_n, x_n) до (x_n, x_{n+1})
        x_next = f(x_vals[-1], r)
        ax.plot([x_vals[-1], x_vals[-1]], [x_vals[-1], x_next], 'r-', alpha=0.7, linewidth=1)
        
        # Горизонталь: от (x_n, x_{n+1}) до (x_{n+1}, x_{n+1})
        ax.plot([x_vals[-1], x_next], [x_next, x_next], 'r-', alpha=0.7, linewidth=1)
        
        x_vals.append(x_next)
        y_vals.append(x_next)
    
    ax.scatter([x0], [0], color='g', s=100, zorder=5, label='Начальная точка')
    ax.set_xlabel('$x_n$')
    ax.set_ylabel('$x_{n+1}$')
    ax.set_title(f'Лестница Ламерея, r={r}, $x_0$={x0}')
    ax.legend()
    ax.grid()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    
    return ax

def find_cycle_length(f, r, x0=0.2, n_iter=1000, tol=1e-6):
    """Определение длины цикла для данного r"""
    # Итерации
    x_vals = [x0]
    for _ in range(n_iter):
        x_vals.append(f(x_vals[-1], r))
    
    # Ищем повторения в последних точках
    last_points = x_vals[-100:]  # Последние 100 точек
    
    # Проверяем циклы длиной до 20
    for cycle_len in range(1, 21):
        # Проверяем, повторяются ли значения с периодом cycle_len
        is_cycle = True
        for i in range(len(last_points) - cycle_len):
            if abs(last_points[i] - last_points[i + cycle_len]) > tol:
                is_cycle = False
                break
        if is_cycle:
            return cycle_len
    
    return None  # Не найдено цикла или хаос

def hard_level():
    """Выполнение заданий Hard level"""
    print("\n\n=== HARD LEVEL ===")
    
    # 1. Лестница Ламерея для разных r
    print("\n1. Построение лестниц Ламерея:")
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    
    # Разные режимы для логистического отображения
    r_values = [2.5, 3.2, 3.5, 3.8]
    titles = ['Сходимость (r=2.5)', 'Цикл периода 2 (r=3.2)', 
              'Цикл периода 4 (r=3.5)', 'Более сложное поведение (r=3.8)']
    
    for i, (r, title) in enumerate(zip(r_values, titles)):
        cobweb(logistic_map, 0.2, r, n_iter=30, ax=axes[i])
        axes[i].set_title(f'{title}')
    
    plt.tight_layout()
    plt.savefig('hard_cobwebs.png', dpi=300)
    plt.show()
    
    # 2. Исследование изменения длины цикла при r ∈ (3, r∞)
    print("\n2. Исследование длины цикла при r ∈ (3, r∞):")
    print("   r∞ ≈ 3.5699456")
    
    r_values = np.linspace(3.0, 3.5699, 20)
    cycle_lengths = []
    
    for r in r_values:
        length = find_cycle_length(logistic_map, r)
        cycle_lengths.append(length if length else 0)
        if length:
            print(f"   r={r:.4f}: цикл периода {length}")
        else:
            print(f"   r={r:.4f}: хаос или цикл >20")
    
    # График зависимости длины цикла от r
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(r_values, cycle_lengths, 'bo-', linewidth=2, markersize=6)
    ax.axvline(x=3.5699456, color='r', linestyle='--', alpha=0.7, label='$r_∞$')
    ax.set_xlabel('Параметр r')
    ax.set_ylabel('Длина цикла')
    ax.set_title('Зависимость длины цикла от параметра r')
    ax.legend()
    ax.grid()
    plt.savefig('hard_cycle_lengths.png', dpi=300)
    plt.show()
    
    # 3. Исследование твоего отображения
    print("\n3. Исследование твоего отображения g(x):")
    
    # Лестница Ламерея для твоего отображения
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    
    r_values_custom = [2.0, 4.0, 5.5, 6.5]
    for i, r in enumerate(r_values_custom):
        cobweb(custom_map, 0.3, r, n_iter=30, ax=axes[i])
        axes[i].set_title(f'r={r}')
    
    plt.tight_layout()
    plt.savefig('hard_custom_cobwebs.png', dpi=300)
    plt.show()
    
    # Изменение длины цикла для твоего отображения
    print("   Изменение длины цикла для твоего отображения:")
    r_max = 6.75  # 27/4
    r_test_values = np.linspace(2.0, min(6.5, r_max), 15)
    
    for r in r_test_values:
        length = find_cycle_length(custom_map, r, x0=0.3)
        if length:
            print(f"   r={r:.3f}: цикл периода {length}")
        elif r < r_max:
            print(f"   r={r:.3f}: сходимость или сложное поведение")

# ================== ОСНОВНАЯ ФУНКЦИЯ ==================

def main():
    """Главная функция, запускающая все уровни"""
    print("=" * 60)
    print("Лабораторная работа: Логистическое отображение")
    print("Автор: [Ваше имя]")
    print("ИСУ: 505362, Вариант: N=2")
    print("=" * 60)
    
    # Запуск уровней по очереди
    easy_level()
    normal_level()
    hard_level()
    
    print("\n" + "=" * 60)
    print("Все уровни выполнены!")
    print("Созданные файлы:")
    print("  - easy_plots.png")
    print("  - normal_plots.png")
    print("  - hard_cobwebs.png")
    print("  - hard_cycle_lengths.png")
    print("  - hard_custom_cobwebs.png")
    print("=" * 60)

if __name__ == "__main__":
    main()