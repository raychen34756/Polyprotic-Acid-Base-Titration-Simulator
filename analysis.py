"""analysis.py - 滴定曲線的計算與分析（第三階段）。"""

import numpy as np

from chemistry import solve_pH, charge_variance, KW, LN10
from solvers import bisection, newton
from chemistry import charge_balance, charge_balance_derivative


def equivalence_volumes(pKa_list, Ca, Va, Cb):
    """各當量點所需強鹼體積（L）。

    第 k 個當量點：酸的第 k 個質子被完全中和，
        Veq_k = k * Ca * Va / Cb
    """
    veq1 = Ca * Va / Cb
    return [k * veq1 for k in range(1, len(pKa_list) + 1)]


def half_equivalence_volumes(pKa_list, Ca, Va, Cb):
    """各半當量點所需強鹼體積（L）：Veq_k 再減去半個 Veq1。"""
    veq1 = Ca * Va / Cb
    return [(k - 0.5) * veq1 for k in range(1, len(pKa_list) + 1)]


def titration_curve(pKa_list, Ca, Va, Cb, Vb_max=None, num_points=600,
                    method="bisection"):
    """掃描加入的強鹼體積，逐點求 pH。

    回傳 (Vb, pH)，兩者都是 numpy 陣列，單位為 L 與 pH。
    Vb_max 預設為 (n + 0.5) 倍的第一當量體積，剛好涵蓋所有當量點後一小段。
    掃描網格會額外加入各當量點與半當量點，確保這些關鍵位置一定被計算。
    """
    n = len(pKa_list)
    veq1 = Ca * Va / Cb
    if Vb_max is None:
        Vb_max = (n + 0.5) * veq1

    special = equivalence_volumes(pKa_list, Ca, Va, Cb) + \
        half_equivalence_volumes(pKa_list, Ca, Va, Cb)
    special = [v for v in special if v <= Vb_max]

    grid = np.concatenate([np.linspace(0.0, Vb_max, num_points), special])
    Vb = np.unique(grid)                      # 排序並去除重複

    pH = np.empty(Vb.size)
    for i, vb in enumerate(Vb):
        pH[i], _, _ = solve_pH(pKa_list, Ca, Va, Cb, vb, method=method)
    return Vb, pH


def find_equivalence_by_slope(Vb, pH, min_rel_slope=0.05):
    """從曲線斜率找當量點：dpH/dVb 的局部最大值。

    只保留斜率超過「全曲線最大斜率 × min_rel_slope」的峰，
    用來濾掉沒有明顯 pH 躍升的雜訊（例如磷酸第三級）。
    回傳這些位置的 Vb 值 list。
    """
    slope = np.gradient(pH, Vb)
    threshold = min_rel_slope * slope.max()
    peaks = []
    for i in range(1, len(slope) - 1):
        if slope[i] > slope[i - 1] and slope[i] >= slope[i + 1] and slope[i] > threshold:
            peaks.append(Vb[i])
    return peaks


def pH_at(Vb_array, pH_array, target_Vb):
    """取出曲線上最接近 target_Vb 那一點的 pH。"""
    idx = int(np.argmin(np.abs(Vb_array - target_Vb)))
    return float(pH_array[idx])


# ----------------------------------------------------------------------
# 第四階段（一）：緩衝容量
# ----------------------------------------------------------------------

def buffer_capacity(pH, pKa_list, C, include_water=True):
    """緩衝容量 beta = dNa/dpH（單位：mol/L 每 pH 單位）。

    意義：要讓溶液 pH 改變 1 個單位，需要加入多少強鹼（濃度）。beta 越大，
    溶液越抗拒 pH 變化。由電荷平衡對 pH 微分可得
        beta = ln10 * ( C * Var(負電荷數) + [H+] + [OH-] )
    include_water=False 時只計算酸本身的貢獻（不含 H+、OH- 項）。
    """
    pH = np.atleast_1d(np.asarray(pH, dtype=float))
    beta = LN10 * C * charge_variance(pH, pKa_list)
    if include_water:
        h = 10.0 ** (-pH)
        beta = beta + LN10 * (h + KW / h)
    return beta


# ----------------------------------------------------------------------
# 第四階段（二）：近似法 vs 精確解
# ----------------------------------------------------------------------
#
# 以下三個是課本常用的簡化公式；「精確解」則來自第二階段的電荷平衡求根。

def pH_exact_initial(pKa_list, C):
    """濃度 C 的純酸溶液的精確 pH（未加鹼）。"""
    return solve_pH(pKa_list, C, 1.0, 1.0, 0.0, method="newton")[0]


def pH_exact_first_equivalence(pKa_list, C):
    """濃度 C 的酸在第一當量點（NaH_(n-1)A 溶液）的精確 pH。"""
    # 取 Ca = Cb = C、Va = Vb = 1 L：加入的強鹼剛好中和第一個質子
    return solve_pH(pKa_list, C, 1.0, C, 1.0, method="newton")[0]


def pH_approx_sqrt(pKa_list, C):
    """近似 1：只看第一級解離，並假設解離量遠小於 C，[H+] = sqrt(Ka1 * C)。"""
    ka1 = 10.0 ** (-pKa_list[0])
    return -np.log10(np.sqrt(ka1 * C))


def pH_approx_quadratic(pKa_list, C):
    """近似 2：只看第一級解離，但不假設解離量很小，解 x^2 + Ka1*x - Ka1*C = 0。"""
    ka1 = 10.0 ** (-pKa_list[0])
    x = (-ka1 + np.sqrt(ka1 ** 2 + 4 * ka1 * C)) / 2
    return -np.log10(x)


def pH_approx_amphiprotic(pKa_list):
    """近似 3：第一當量點（兩性物種）pH = (pKa1 + pKa2) / 2，與濃度無關。"""
    return (pKa_list[0] + pKa_list[1]) / 2


def approximation_errors(pKa_list, conc_array):
    """對一系列濃度，計算各近似法與精確解的 pH 誤差（近似 − 精確）。

    回傳 dict：{"sqrt": 陣列, "quadratic": 陣列, "amphiprotic": 陣列（僅 n >= 2）}
    """
    conc = np.asarray(conc_array, dtype=float)
    exact0 = np.array([pH_exact_initial(pKa_list, c) for c in conc])

    errors = {
        "sqrt": np.array([pH_approx_sqrt(pKa_list, c) for c in conc]) - exact0,
        "quadratic": np.array([pH_approx_quadratic(pKa_list, c) for c in conc]) - exact0,
    }
    if len(pKa_list) >= 2:
        exact1 = np.array([pH_exact_first_equivalence(pKa_list, c) for c in conc])
        errors["amphiprotic"] = pH_approx_amphiprotic(pKa_list) - exact1
    return errors


# ----------------------------------------------------------------------
# 第四階段（三）：二分法 vs 牛頓法的收斂比較
# ----------------------------------------------------------------------

def convergence_comparison(pKa_list, Ca, Va, Cb, Vb, tol=1e-13):
    """記錄兩種求根法在同一點的逐步誤差。

    回傳 (err_bisection, err_newton, root)，誤差 = |每步近似值 − 根|，
    其中 root 取自收斂後的牛頓法。誤差下限設為 1e-16 以便畫對數圖。
    """
    V = Va + Vb
    C = Ca * Va / V
    Na = Cb * Vb / V
    f = lambda x: float(charge_balance(x, pKa_list, C, Na)[0])
    df = lambda x: float(charge_balance_derivative(x, pKa_list, C)[0])

    root, _, hist_n = newton(f, df, 7.0, tol=tol)
    _, _, hist_b = bisection(f, -2.0, 16.0, tol=tol)

    err_b = np.maximum(np.abs(np.array(hist_b) - root), 1e-16)
    err_n = np.maximum(np.abs(np.array(hist_n) - root), 1e-16)
    return err_b, err_n, root


def iteration_counts(pKa_list, Ca, Va, Cb, Vb_array):
    """對一系列 Vb，回傳兩種方法各自所需的迭代次數 (bisection, newton)。"""
    it_b, it_n = [], []
    for vb in Vb_array:
        it_b.append(solve_pH(pKa_list, Ca, Va, Cb, vb, method="bisection")[1])
        it_n.append(solve_pH(pKa_list, Ca, Va, Cb, vb, method="newton")[1])
    return np.array(it_b), np.array(it_n)
