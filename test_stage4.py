"""test_stage4.py - 第四階段驗證：緩衝容量、近似法誤差、收斂比較。

執行方式：  python test_stage4.py
"""

import numpy as np

from data import get_pka
from chemistry import mean_charge, KW
from analysis import (buffer_capacity, approximation_errors,
                      convergence_comparison, iteration_counts)

CONC = np.array([1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0])


def test_buffer_numerical_derivative():
    """beta 的定義是 dNa/dpH。用電荷平衡算出 Na(pH) 再做數值微分，
    應與解析公式 beta = ln10*(C*Var + [H+] + [OH-]) 吻合。"""
    pka, C = get_pka("磷酸"), 0.1
    pH = np.linspace(0, 14, 14001)
    h = 10.0 ** (-pH)
    Na = C * mean_charge(pH, pka) + KW / h - h        # 由電荷平衡解出的 [Na+]
    numeric = np.gradient(Na, pH)
    analytic = buffer_capacity(pH, pka, C)

    rel = np.abs(numeric - analytic)[50:-50] / analytic[50:-50]
    assert rel.max() < 1e-4, rel.max()
    print(f"緩衝容量：解析式與數值微分最大相對誤差 = {rel.max():.1e}")


def test_buffer_peaks():
    """單質子酸的最大緩衝容量在 pH = pKa，值為 ln10*C/4；多質子酸每個 pKa 附近各有一峰。"""
    pH = np.linspace(0, 14, 14001)

    pka, C = get_pka("醋酸"), 0.1
    beta = buffer_capacity(pH, pka, C, include_water=False)
    assert abs(pH[np.argmax(beta)] - pka[0]) < 0.005
    assert abs(beta.max() - np.log(10) * C / 4) < 1e-6
    print(f"醋酸  最大 β = {beta.max():.5f}（理論 ln10·C/4 = {np.log(10) * C / 4:.5f}），位於 pH = {pH[np.argmax(beta)]:.2f}")

    pka = get_pka("磷酸")
    beta = buffer_capacity(pH, pka, C, include_water=False)
    for k, p in enumerate(pka, start=1):
        window = (pH > p - 0.5) & (pH < p + 0.5)
        peak_pH = pH[window][np.argmax(beta[window])]
        assert abs(peak_pH - p) < 0.05, (k, peak_pH, p)
    print("磷酸  三個緩衝峰分別位於各 pKa 附近 ✔")


def test_approximations():
    """近似法的誤差：高濃度好、低濃度壞；二次方程式法優於開根號法。"""
    # 醋酸：二次方程式法在 0.1 M 幾乎精確；開根號法在 1e-6 M 嚴重失準
    e = approximation_errors(get_pka("醋酸"), CONC)
    assert abs(e["quadratic"][5]) < 0.005
    assert abs(e["sqrt"][0]) > 0.5
    print(f"醋酸  1e-6 M：開根號法誤差 {e['sqrt'][0]:+.3f}、二次方程式法 {e['quadratic'][0]:+.3f}")

    # 磷酸：第一級偏強酸，開根號法在 0.1 M 就有明顯誤差，且濃度越低越糟
    e = approximation_errors(get_pka("磷酸"), CONC)
    assert abs(e["sqrt"][5]) > 0.04
    assert abs(e["quadratic"][5]) < 0.005
    assert np.all(np.diff(np.abs(e["sqrt"])) < 0)       # 濃度升高，誤差單調縮小
    assert abs(e["amphiprotic"][-1]) < 0.01             # 1 M 時 (pKa1+pKa2)/2 很準
    print(f"磷酸  0.1 M：開根號法 {e['sqrt'][5]:+.3f}、二次方程式法 {e['quadratic'][5]:+.3f}、"
          f"(pKa1+pKa2)/2 法 {e['amphiprotic'][5]:+.3f}")

    # 碳酸：(pKa1+pKa2)/2 在稀溶液中因水的解離而大幅失準
    e = approximation_errors(get_pka("碳酸"), CONC)
    assert abs(e["amphiprotic"][0]) > 1.0
    print(f"碳酸  1e-6 M：(pKa1+pKa2)/2 法誤差 {e['amphiprotic'][0]:+.2f} pH")

    # 草酸：pKa1 很小（強酸），稀溶液時連二次方程式法也失準（忽略了第二級與水）
    e = approximation_errors(get_pka("草酸"), CONC)
    assert abs(e["quadratic"][0]) > 0.2
    print(f"草酸  1e-6 M：二次方程式法仍有 {e['quadratic'][0]:+.3f} 的誤差（忽略第二級與水）")


def test_convergence():
    """牛頓法收斂更快；接近根時誤差呈（超）二次方縮小。"""
    pka = get_pka("磷酸")
    Ca, Va, Cb = 0.1, 0.025, 0.1

    err_b, err_n, root = convergence_comparison(pka, Ca, Va, Cb, 0.0125)
    assert err_b[-1] < 1e-12 and err_n[-1] < 1e-12
    assert len(err_n) < len(err_b)

    for k in range(len(err_n) - 1):
        if err_n[k] < 0.1 and err_n[k + 1] > 1e-15:
            assert err_n[k + 1] < err_n[k] ** 1.5, (k, err_n[k], err_n[k + 1])

    Vb = np.linspace(0.0, 0.085, 60)
    it_b, it_n = iteration_counts(pka, Ca, Va, Cb, Vb)
    assert it_n.max() < it_b.min()
    print(f"收斂  單點：二分法 {len(err_b)} 次、牛頓法 {len(err_n)} 次｜"
          f"整條曲線：二分法 {it_b.min()}～{it_b.max()} 次、牛頓法 {it_n.min()}～{it_n.max()} 次")


if __name__ == "__main__":
    test_buffer_numerical_derivative()
    test_buffer_peaks()
    test_approximations()
    test_convergence()
    print("\n第四階段所有檢查通過 ✔")
