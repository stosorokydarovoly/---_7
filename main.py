import numpy as np
from scipy.optimize import linprog, milp, LinearConstraint, Bounds, minimize

#task 1
def task_1():
    print(f"\n1\n")

    #sub-task 1.1
    c = [-29, -45, 0, 0]

    A_eq = [
        [2, 8, 1, 0],
        [4, 4, 0, 1],
    ]
    b_eq = [60, 60]

    A_ub = [
        [1, -1, -3, 0],
    ]
    b_ub = [5]

    bounds = [
        (0, None),
        (0, 5),
        (0, None),
        (-3, None),
    ]

    #sub-task 1.2
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method='highs')

    print(f"x1 = {res.x[0]:.4f}")
    print(f"x2 = {res.x[1]:.4f}")
    print(f"x3 = {res.x[2]:.4f}")
    print(f"x4 = {res.x[3]:.4f}")
    print(f"Максимальная прибыль = {-res.fun:.4f}")

#task 2
def task_2():
    print(f"\n2\n")

    #sub-task 2.1
    weights = [20, 30, 40, 25, 15, 35, 10, 45, 50, 20]
    values = [40, 60, 70, 50, 30, 65, 20, 80, 90, 35]
    capacity = 100
    n = len(weights)

    c = -np.array(values, dtype=float)
    constraints = LinearConstraint(np.array(weights, dtype=float), -np.inf, capacity)
    bounds = Bounds(0, 1)
    integrality = np.ones(n)

    #sub-task 2.2
    res = milp(c=c, constraints=constraints, bounds=bounds, integrality=integrality)

    chosen = []
    total_w = 0
    total_v = 0
    for i, xi in enumerate(res.x):
        take = int(round(xi))
        print(f"x{i+1} = {take}  (w={weights[i]}, v={values[i]})")
        if take:
            chosen.append(i + 1)
            total_w += weights[i]
            total_v += values[i]

    print(f"\nВзяты предметы: {chosen}")
    print(f"Суммарный вес: {total_w} / {capacity}")
    print(f"Максимальная ценность: {total_v}")

#task 3
def task_3():
    print(f"\n3\n")

    #sub-task 3.1
    mu = np.array([0.10, 0.12, 0.15])
    sigma = np.array([
        [0.04, 0.01, 0.00],
        [0.01, 0.09, 0.02],
        [0.00, 0.02, 0.16],
    ])

    def objective(w):
        return w @ sigma @ w

    def objective_grad(w):
        return 2 * sigma @ w

    constraints = [
        {'type': 'eq', 'fun': lambda w: np.sum(w) - 1},
        {'type': 'ineq', 'fun': lambda w: mu @ w - 0.12},
    ]

    bounds = [(0, None), (0, None), (0, None)]
    w0 = np.array([1 / 3, 1 / 3, 1 / 3])

    #sub-task 3.2
    res = minimize(
        objective,
        w0,
        method='SLSQP',
        jac=objective_grad,
        bounds=bounds,
        constraints=constraints,
        options={'ftol': 1e-12, 'disp': False},
    )

    print(f"w1 = {res.x[0]:.6f}")
    print(f"w2 = {res.x[1]:.6f}")
    print(f"w3 = {res.x[2]:.6f}")
    print(f"Сумма весов = {res.x.sum():.6f}")
    print(f"Ожидаемая доходность = {mu @ res.x:.6f}")
    print(f"Дисперсия портфеля = {res.fun:.6f}")
    print(f"Ср.кв. отклонение = {np.sqrt(res.fun):.6f}")


task_1()
input("Нажмите для продолжения...")
task_2()
input("Нажмите для продолжения...")
task_3()