"""solvers.py - 自己實作的數值求根法（二分法、牛頓法）。

兩個函式都回傳 (root, iterations, history)：
    root       : 求得的根
    iterations : 迭代次數
    history    : 每次迭代的近似值 list（第四階段畫收斂比較圖會用到）
"""

import math


def bisection(f, a, b, tol=1e-10, max_iter=200):
    """二分法：在區間 [a, b] 內求 f(x) = 0 的根。

    前提：f(a) 與 f(b) 異號（區間內一定有根）。
    每次把區間縮小一半，所以收斂速度穩定但較慢。
    """
    fa, fb = f(a), f(b)
    if fa * fb > 0:
        raise ValueError(f"區間 [{a}, {b}] 兩端 f 同號（f(a)={fa:.3g}, f(b)={fb:.3g}），無法使用二分法")

    history = []
    for iteration in range(1, max_iter + 1):
        mid = (a + b) / 2
        history.append(mid)
        fmid = f(mid)

        if fmid == 0 or (b - a) / 2 < tol:
            return mid, iteration, history

        if fa * fmid < 0:        # 根在左半邊
            b, fb = mid, fmid
        else:                    # 根在右半邊
            a, fa = mid, fmid

    raise RuntimeError(f"二分法在 {max_iter} 次迭代內未收斂")


def newton(f, df, x0, tol=1e-10, max_iter=100, max_step=2.0):
    """牛頓法：x_new = x - f(x) / f'(x)。

    收斂很快（接近根時誤差平方縮小），但可能因起點不佳而跳太遠。
    max_step 限制每步最大位移（阻尼），避免在平坦區域一步衝出去。
    """
    x = x0
    history = []
    for iteration in range(1, max_iter + 1):
        slope = df(x)
        if slope == 0:
            raise ZeroDivisionError(f"x = {x} 處導數為 0，牛頓法無法繼續")

        step = -f(x) / slope
        step = max(-max_step, min(max_step, step))   # 限制步長
        x = x + step
        history.append(x)

        if abs(step) < tol:
            return x, iteration, history

    raise RuntimeError(f"牛頓法在 {max_iter} 次迭代內未收斂")


if __name__ == "__main__":
    # 簡單測試：求 sqrt(2)，即 x^2 - 2 = 0 的正根
    g = lambda x: x ** 2 - 2
    dg = lambda x: 2 * x
    r1, n1, _ = bisection(g, 0, 2)
    r2, n2, _ = newton(g, dg, 1.0)
    print(f"二分法：{r1:.10f}({n1} 次)")
    print(f"牛頓法：{r2:.10f}({n2} 次)")
    print(f"真值  ：{math.sqrt(2):.10f}")
