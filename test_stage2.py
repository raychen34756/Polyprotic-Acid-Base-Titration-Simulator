"""test_stage2.py - 第二階段驗證：電荷平衡 + 求根法。

執行方式：  python test_stage2.py
"""

import numpy as np

from data import get_pka
from chemistry import solve_pH, volume_of_base_for_pH


def test_acetic_acid():
    """0.1 M 醋酸，用已知的化學結果驗證。"""
    pka = get_pka("醋酸")
    Ca, Va, Cb = 0.1, 0.025, 0.1

    # 初始（未加鹼）：近似解 pH = 0.5*(pKa - log C) ≈ 2.88
    pH0, _, _ = solve_pH(pka, Ca, Va, Cb, 0.0)
    assert abs(pH0 - 2.88) < 0.01, pH0

    # 半當量點：pH ≈ pKa = 4.76
    pH_half, _, _ = solve_pH(pka, Ca, Va, Cb, Va / 2)
    assert abs(pH_half - 4.76) < 0.02, pH_half

    # 當量點：A- 水解，pH ≈ 8.73
    pH_eq, _, _ = solve_pH(pka, Ca, Va, Cb, Va)
    assert abs(pH_eq - 8.73) < 0.02, pH_eq

    # 過量強鹼：Vb = 1.2 * Va，[OH-] 由過量 NaOH 決定
    Vb = 1.2 * Va
    excess = (Cb * Vb - Ca * Va) / (Va + Vb)
    expected = 14 + np.log10(excess)
    pH_ex, _, _ = solve_pH(pka, Ca, Va, Cb, Vb)
    assert abs(pH_ex - expected) < 0.01, (pH_ex, expected)

    print(f"醋酸  初始 pH = {pH0:.3f}|半當量點 = {pH_half:.3f}|"
          f"當量點 = {pH_eq:.3f}|過量鹼 = {pH_ex:.3f}")


def test_methods_agree():
    """二分法與牛頓法在整條滴定曲線上結果應一致（磷酸）。"""
    pka = get_pka("磷酸")
    Ca, Va, Cb = 0.1, 0.025, 0.1
    worst = 0.0
    iters_bis, iters_new = [], []

    for Vb in np.linspace(0.0, 0.085, 86):
        p1, n1, _ = solve_pH(pka, Ca, Va, Cb, Vb, method="bisection")
        p2, n2, _ = solve_pH(pka, Ca, Va, Cb, Vb, method="newton")
        worst = max(worst, abs(p1 - p2))
        iters_bis.append(n1)
        iters_new.append(n2)

    assert worst < 1e-6, f"兩種方法最大差異 {worst:.2e}"
    print(f"磷酸  兩法最大差異 = {worst:.2e}｜平均迭代次數：二分法 "
          f"{np.mean(iters_bis):.1f}、牛頓法 {np.mean(iters_new):.1f}")


def test_inverse_crosscheck():
    """交叉驗證：給 pH 直接算 Vb,再用 solve_pH 算回 pH,應完全吻合。"""
    for name in ("磷酸", "檸檬酸", "碳酸", "甘胺酸"):
        pka = get_pka(name)
        Ca, Va, Cb = 0.05, 0.020, 0.1
        for pH_target in (2.0, 3.5, 5.0, 7.0, 9.0, 11.0):
            Vb = float(volume_of_base_for_pH(pH_target, pka, Ca, Va, Cb)[0])
            if Vb < 0:      # 這個 pH 在純酸溶液本身就達不到，略過
                continue
            pH_back, _, _ = solve_pH(pka, Ca, Va, Cb, Vb)
            assert abs(pH_back - pH_target) < 1e-6, (name, pH_target, pH_back)
    print("交叉驗證(反算 Vb → 求 pH)全部吻合")


if __name__ == "__main__":
    test_acetic_acid()
    test_methods_agree()
    test_inverse_crosscheck()
    print("\n第二階段所有檢查通過 ✔")
