"""main.py - 多質子酸鹼滴定模擬與物種分布分析器。

執行方式：
    python main.py            # 預設分析磷酸
    python main.py 檸檬酸      # 指定資料庫中的酸

會先執行驗證，再繪製並儲存下列圖表到 figures/ 資料夾，最後一次顯示所有視窗：
    1. 物種分布圖            2. 滴定曲線
    3. 緩衝容量              4. 近似法誤差
    5. 二分法 vs 牛頓法收斂
"""

import os
import sys

import numpy as np
import matplotlib.pyplot as plt

from data import list_acids, get_pka, parse_pka
from chemistry import alpha_fractions
from plotting import (plot_species_distribution, plot_titration_curve,
                      plot_buffer_capacity, plot_approximation_errors,
                      plot_convergence)

CA, VA = 0.1, 0.025      # 酸：0.1 M(或自訂)、25 mL；強鹼：和酸相同
def ask_custom_acid():
    """用 input() 詢問使用者，回傳 (名稱, pKa list, 濃度 M)。"""
    name=input("請輸入酸的名稱：").strip()
    name=name or "自訂酸"
    while True:
        text = input("請輸入 pKa：")
        try:
            pka = parse_pka(text)
            break                      # 成功就跳出迴圈
        except ValueError as e:
            print("輸入有誤：", e)     # 失敗就印出原因，回到迴圈開頭重問
    while True:
        conc_text=input("請輸入濃度：")
        try:
            conc=float(conc_text)
        except ValueError:
            print(f'「{conc_text}」不是數字')
            continue
        if 0<conc<=20:
            break        
        print(f'濃度{conc}超出範圍，必須大於 0 且不超過 20M')        
    return name,pka,conc

def run_checks():
    """用已知的化學結果驗證 alpha_fractions 是否正確（第一階段）。"""
    pH = np.linspace(0, 14, 200)
    for name in list_acids():
        total = alpha_fractions(pH, get_pka(name)).sum(axis=0)
        assert np.allclose(total, 1.0), f"{name} 的分率總和不是 1"

    pka = get_pka("磷酸")
    for k in range(len(pka)):
        a = alpha_fractions(pka[k], pka)[:, 0]
        assert abs(a[k] - a[k + 1]) < 0.01, f"磷酸 pKa{k + 1} 處分率不相等"

    assert alpha_fractions(0.0, pka)[0, 0] > 0.99
    assert alpha_fractions(14.0, pka)[-1, 0] > 0.9
    print("基本檢查通過 ✔（完整驗證請執行 test_stage2.py、test_stage3.py、test_stage4.py）")


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "磷酸"
    if name=="自訂":
        name,pka,ca=ask_custom_acid()
    else:
        pka = get_pka(name)           # 名稱不存在時會提示可用的酸
        ca=CA
    cb=ca                             # 強鹼濃度 = 酸濃度，使當量點固定在 Va 的整數倍

    run_checks()
    print(f"\n分析對象：{name}，pKa = {pka}")

    os.makedirs("figures", exist_ok=True)
    out = lambda fname: os.path.join("figures", fname)

    plot_species_distribution(name, pka, save_path=out("species_distribution.png"), show=False)
    plot_titration_curve(name, pka, ca, VA, cb, save_path=out("titration_curve.png"), show=False)
    plot_buffer_capacity(name, pka, ca, save_path=out("buffer_capacity.png"), show=False)
    plot_approximation_errors(name, pka, save_path=out("approximation_errors.png"), show=False)
    plot_convergence(name, pka, ca, VA, cb, save_path=out("convergence.png"), show=False)

    print("圖表已儲存到 figures/ 資料夾")
    plt.show()


if __name__ == "__main__":
    main()
