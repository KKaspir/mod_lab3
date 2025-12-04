import numpy as np


class TableauSimplex:

    def __init__(self):
        self.table = None
        self.basis_index = []
        self.var_names = []
        self.max_iter = 150
        self.no_solution = False
        self.iteration = 0

    # Форматированный вывод таблицы
    def print_table(self, entering=None, leaving=None, pivot_pos=None):
        print(f"\nИтерация {self.iteration}")

        if entering is not None and leaving is not None and pivot_pos is not None:
            r, c = pivot_pos
            print(f"Вводимая переменная: {entering} (столбец {c})")
            print(f"Выводимая переменная: {leaving} (строка {r})")
            print(f"Разрешающий элемент: [{r}, {c}] = {self.table[r, c]:.4f}")

        # Формирование таблицы
        headers = ["Базис", "Св.член"] + self.var_names
        col_width = 10

        # Заголовок
        print("-" * (len(headers) * (col_width + 3)))
        header_row = " | ".join(h.center(col_width) for h in headers)
        print(header_row)
        print("-" * (len(headers) * (col_width + 3)))

        # строки таблицы
        for i in range(self.table.shape[0]):
            if i < len(self.basis_index):
                basis_name = self.var_names[self.basis_index[i]]
            else:
                basis_name = "F"

            row_values = [basis_name] + [f"{x:.3f}" for x in self.table[i]]
            row = " | ".join(v.center(col_width) for v in row_values)
            print(row)

        print("-" * (len(headers) * (col_width + 3)))

        # Вывод текущего базиса
        basis_names = [self.var_names[i] for i in self.basis_index]
        print("Текущий базис: " + ", ".join(basis_names))


    # Построение таблицы
    def construct(self, A, b, c, maximize=True):

        if not maximize:
            c = -c

        m, n = A.shape

        self.var_names = [f"x{i+1}" for i in range(n)]
        slack_names = [f"x{n + i + 1}" for i in range(m)]
        self.var_names.extend(slack_names)

        self.table = np.zeros((m + 1, n + m + 1))

        for i in range(m):
            self.table[i, 0] = b[i]
            self.table[i, 1:n + 1] = A[i]
            self.table[i, n + 1 + i] = 1.0

        # Целевая функция
        self.table[m, 1:n + 1] = -c

        self.basis_index = list(range(n, n + m))

        self.iteration = 0
        self.print_table()     # вывод начальной таблицы

    def pick_column(self):
        last = self.table[-1, 1:]
        negative_positions = np.where(last < -1e-10)[0]
        if len(negative_positions) == 0:
            return None
        worst = negative_positions[np.argmin(last[negative_positions])]
        return worst + 1

    def pick_row(self, col):
        m = self.table.shape[0] - 1
        best_row = None
        best_ratio = float("inf")

        for i in range(m):
            if self.table[i, col] > 1e-12:
                ratio = self.table[i, 0] / self.table[i, col]
                if 0 <= ratio < best_ratio:
                    best_ratio = ratio
                    best_row = i

        return best_row

    def perform_pivot(self, row, col):
        pivot = self.table[row, col]
        new_table = self.table.copy()

        new_table[row] = new_table[row] / pivot

        for i in range(self.table.shape[0]):
            if i != row:
                factor = self.table[i, col] / pivot
                new_table[i] = self.table[i] - factor * self.table[row]

        self.table = new_table

        self.basis_index[row] = col - 1

    def is_optimal(self):
        return np.all(self.table[-1, 1:] >= -1e-10)

    def solve(self):
        while self.iteration < self.max_iter:

            if self.is_optimal():
                print("Достигнута оптимальность.")
                return

            col = self.pick_column()
            if col is None:
                print("Нет отрицательных коэффициентов в последней строке.")
                return

            row = self.pick_row(col)
            if row is None:
                print("Целевая функция не ограничена.")
                self.no_solution = True
                return

            self.perform_pivot(row, col)

            self.iteration += 1
            self.print_table()     # ❗ вывод таблицы после каждой итерации

        print("Превышено число итераций.")
        self.no_solution = True

    def extract_answer(self, count_x, maximize=True):
        result = np.zeros(count_x)

        for i, var_idx in enumerate(self.basis_index):
            if var_idx < count_x:
                result[var_idx] = self.table[i, 0]

        F = self.table[-1, 0]
        if not maximize:
            F = -F

        return result, F


# МОЯ МОДЕЛЬ ВАРИАНТА 17
A_base = np.array([
    [0.05, 0.04, 0.01],
    [0.02, 0.06, 0.03]
], dtype=float)

b_base = np.array([200, 150], dtype=float)

A_bounds = np.array([
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1]
], dtype=float)

b_bounds = np.array([1000, 2500, 3800], dtype=float)

A = np.vstack([A_base, A_bounds])
b = np.concatenate([b_base, b_bounds])

c = np.array([0.3, 0.75, 0.35])

# ЗАПУСК РЕШЕНИЯ
solver = TableauSimplex()
solver.construct(A, b, c, maximize=True)
solver.solve()

x_opt, F_opt = solver.extract_answer(count_x=len(c), maximize=True)

print("\n\nИТОГОВОЕ РЕШЕНИЕ")
print("-----------------")
for i, val in enumerate(x_opt, 1):
    print(f"x{i} = {val:.6f}")

print(f"\nОптимальное значение F = {F_opt:.6f}")
