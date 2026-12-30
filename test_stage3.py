"""test_stage3.py - 第三階段驗證：滴定曲線、當量點、半當量點。

執行方式：  python test_stage3.py
"""

import numpy as np

from data import get_pka
from analysis import (titration_curve, equivalence_volumes,
                      half_equivalence_volumes, find_equivalence_by_slope, pH_at)

CA, VA, CB = 0.1, 0.025, 0.1          # 0.1 M、25 mL 的酸，以 0.1 M NaOH 滴定


def curve(name):
    pka = get_pka(name)
    Vb, pH = titration_curve(pka, CA, VA, CB)
    return pka, Vb, pH


def test_monotonic():
    """加入強鹼,pH 只會上升，不會下降。"""
    for name in ("醋酸", "磷酸", "檸檬酸", "碳酸", "草酸", "甘胺酸"):
        _, _, pH = curve(name)
        assert np.all(np.diff(pH) >= -1e-9), f"{name} 的滴定曲線不是單調遞增"
    print("所有酸的滴定曲線皆單調遞增")


def test_acetic():
    """單質子酸：半當量點 pH = pKa,斜率最大處 = 當量點。"""
    pka, Vb, pH = curve("醋酸")
    veq = equivalence_volumes(pka, CA, VA, CB)
    vhalf = half_equivalence_volumes(pka, CA, VA, CB)

    assert abs(pH_at(Vb, pH, vhalf[0]) - pka[0]) < 0.02

    peaks = find_equivalence_by_slope(Vb, pH)
    assert len(peaks) == 1 and abs(peaks[0] - veq[0]) / veq[0] < 0.01, peaks
    print(f"醋酸  半當量點 pH = {pH_at(Vb, pH, vhalf[0]):.3f}(pKa = {pka[0]})|"
          f"斜率法當量點 = {peaks[0] * 1000:.2f} mL(理論 {veq[0] * 1000:.2f} mL)")


def test_phosphoric():
    """磷酸:前兩個當量點明顯;pKa2 處半當量點吻合,pKa1 處因 H+ 不可忽略而偏離。"""
    pka, Vb, pH = curve("磷酸")
    veq = equivalence_volumes(pka, CA, VA, CB)
    vhalf = half_equivalence_volumes(pka, CA, VA, CB)

    peaks = find_equivalence_by_slope(Vb, pH)
    assert len(peaks) == 2
    for p, v in zip(peaks, veq[:2]):
        assert abs(p - v) / v < 0.01

    half = [pH_at(Vb, pH, v) for v in vhalf]
    assert abs(half[1] - pka[1]) < 0.02          # pKa2：兩級相距夠遠，近似成立
    print("磷酸  半當量點 pH vs pKa:" +
          "|".join(f"{h:.2f} vs {p}" for h, p in zip(half, pka)))
    print(f"      第 1 級偏差 {half[0] - pka[0]:+.2f}（強酸性，[H+] 不可忽略）、"
          f"第 3 級偏差 {half[2] - pka[2]:+.2f}(pKa3 太高，受水的解離影響)")


def test_citric():
    """檸檬酸三個 pKa 很接近，前兩個 pH 躍升被『糊掉』，只剩最後一個明顯。"""
    pka, Vb, pH = curve("檸檬酸")
    veq = equivalence_volumes(pka, CA, VA, CB)
    peaks = find_equivalence_by_slope(Vb, pH)
    assert len(peaks) == 1 and abs(peaks[0] - veq[2]) / veq[2] < 0.01, peaks
    print(f"檸檬酸 只偵測到 {len(peaks)} 個明顯當量點：{peaks[0] * 1000:.2f} mL(第 3 個)")


if __name__ == "__main__":
    test_monotonic()
    test_acetic()
    test_phosphoric()
    test_citric()
    print("\n第三階段所有檢查通過 ✔")
