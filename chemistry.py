"""chemistry.py - 多質子酸的平衡計算。

對 n 質子酸 H_nA,各物種的分率(alpha)為：

    alpha_k = (Ka1*Ka2*...*Ka_k * [H+]^(n-k)) / D
    D       = [H+]^n + Ka1*[H+]^(n-1) + Ka1*Ka2*[H+]^(n-2) + ... + Ka1*...*Ka_n

其中 k = 0 代表完全質子化的 H_nA,k = n 代表完全去質子化的 A^(n-)。
"""

import numpy as np

from solvers import bisection, newton

KW = 1.0e-14   # 水的離子積（25 °C）
LN10 = np.log(10.0)


def alpha_fractions(pH, pKa_list):
    """計算各物種分率。

    參數
    ----
    pH : float 或 array-like
        溶液 pH(可以是單一數值或整條 pH 陣列)。
    pKa_list : list of float
        依序為 pKa1, pKa2, ...。

    回傳
    ----
    numpy.ndarray,形狀為 (n+1, len(pH))。
    第 k 列是物種 H_(n-k)A^(k-) 的分率；每個 pH 下各列總和為 1。
    """
    pH = np.atleast_1d(np.asarray(pH, dtype=float))
    ka = 10.0 ** (-np.asarray(pKa_list, dtype=float))
    n = len(ka)
    h = 10.0 ** (-pH)

    terms = np.empty((n + 1, pH.size))
    cumulative = 1.0                      # Ka1*Ka2*...*Ka_k 的累乘
    for k in range(n + 1):
        if k > 0:
            cumulative *= ka[k - 1]
        terms[k] = cumulative * h ** (n - k)

    return terms / terms.sum(axis=0)


def species_labels(n):
    """產生 n 質子酸各物種的標籤，例如 n=3 → ['H3A', 'H2A-', 'HA2-', 'A3-']。"""
    labels = []
    for k in range(n + 1):
        protons = n - k
        if protons == 0:
            base = "A"
        elif protons == 1:
            base = "HA"
        else:
            base = f"H{protons}A"
        charge = "" if k == 0 else ("-" if k == 1 else f"{k}-")
        labels.append(base + charge)
    return labels


def average_proton_number(pH, pKa_list):
    """平均每個酸分子帶幾個質子（之後做電荷平衡、滴定曲線會用到）。"""
    alphas = alpha_fractions(pH, pKa_list)
    n = len(pKa_list)
    protons = np.arange(n, -1, -1)        # [n, n-1, ..., 0]
    return protons @ alphas


# ----------------------------------------------------------------------
# 第二階段：電荷平衡與 pH 求解
# ----------------------------------------------------------------------
#
# 加入 Vb 的強鹼（NaOH）後，總體積 V = Va + Vb：
#     C  = Ca * Va / V      （酸的總濃度）
#     Na = Cb * Vb / V      （Na+ 濃度）
#
# 電荷平衡：  [Na+] + [H+] = [OH-] + C * (平均負電荷數)
# 移項得 f(pH) = Na + [H+] - Kw/[H+] - C * (平均負電荷數) = 0，解這個方程式即得 pH。


def mean_charge(pH, pKa_list):
    """平均每個酸根帶幾個負電荷 = n - 平均質子數。"""
    return len(pKa_list) - average_proton_number(pH, pKa_list)


def charge_variance(pH, pKa_list):
    """負電荷數的變異數（牛頓法的導數會用到）。"""
    alphas = alpha_fractions(pH, pKa_list)
    k = np.arange(len(pKa_list) + 1)          # 各物種的負電荷數 [0, 1, ..., n]
    return (k ** 2) @ alphas - (k @ alphas) ** 2


def charge_balance(pH, pKa_list, C, Na):
    """電荷平衡函式 f(pH);f = 0 時的 pH 即為溶液 pH。"""
    pH = np.atleast_1d(np.asarray(pH, dtype=float))
    h = 10.0 ** (-pH)
    return Na + h - KW / h - C * mean_charge(pH, pKa_list)


def charge_balance_derivative(pH, pKa_list, C):
    """df/dpH。

    推導:d[H+]/dpH = -ln10*[H+],d(Kw/[H+])/dpH = +ln10*Kw/[H+],
    平均電荷對 pH 的導數 = ln10 * 變異數。所以
        f'(pH) = -ln10 * ( [H+] + Kw/[H+] + C * Var )
    恆為負值，表示 f 對 pH 嚴格遞減，根唯一。
    """
    pH = np.atleast_1d(np.asarray(pH, dtype=float))
    h = 10.0 ** (-pH)
    return -LN10 * (h + KW / h + C * charge_variance(pH, pKa_list))


def solve_pH(pKa_list, Ca, Va, Cb, Vb, method="bisection", tol=1e-10):
    """計算滴定過程中某一點的 pH。

    參數
    ----
    pKa_list : 酸的 pKa list
    Ca, Va   : 酸的初始濃度 (M) 與體積 (L)
    Cb, Vb   : 強鹼濃度 (M) 與已加入體積 (L)
    method   : "bisection" 或 "newton"

    回傳 (pH, 迭代次數, 歷程 list)。
    """
    V = Va + Vb
    C = Ca * Va / V
    Na = Cb * Vb / V

    f = lambda x: float(charge_balance(x, pKa_list, C, Na)[0])

    if method == "bisection":
        return bisection(f, -2.0, 16.0, tol=tol)
    if method == "newton":
        df = lambda x: float(charge_balance_derivative(x, pKa_list, C)[0])
        return newton(f, df, 7.0, tol=tol)
    raise ValueError("method 必須是 'bisection' 或 'newton'")


def volume_of_base_for_pH(pH, pKa_list, Ca, Va, Cb):
    """反過來：給定 pH,直接算出需要加入多少強鹼體積 Vb(不需求根)。

    由電荷平衡解 Vb:
        Vb = Va * (Ca*z + [OH-] - [H+]) / (Cb - [OH-] + [H+])
    其中 z 是平均負電荷數。用來交叉驗證 solve_pH。
    """
    pH = np.asarray(pH, dtype=float)
    h = 10.0 ** (-pH)
    oh = KW / h
    z = mean_charge(pH, pKa_list)
    return Va * (Ca * z + oh - h) / (Cb - oh + h)
