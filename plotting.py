"""plotting.py - Matplotlib 繪圖函式。"""

import numpy as np
import matplotlib.pyplot as plt

from chemistry import alpha_fractions, species_labels

# 設定中文字體（依序嘗試，找不到就用預設字體）
plt.rcParams["font.sans-serif"] = [
    "Microsoft JhengHei", "PingFang TC", "Noto Sans CJK TC",
    "Arial Unicode MS", "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False


def plot_species_distribution(name, pKa_list, pH_min=0.0, pH_max=14.0,
                              num_points=500, save_path=None, show=True):
    """繪製物種分布圖（alpha 分率 vs pH），並以虛線標出各 pKa。"""
    pH = np.linspace(pH_min, pH_max, num_points)
    alphas = alpha_fractions(pH, pKa_list)
    labels = species_labels(len(pKa_list))

    fig, ax = plt.subplots(figsize=(8, 5))
    for k in range(len(labels)):
        ax.plot(pH, alphas[k], linewidth=2, label=labels[k])

    for i, pka in enumerate(pKa_list, start=1):
        ax.axvline(pka, color="gray", linestyle="--", linewidth=0.8)
        ax.text(pka, 1.03, f"pKa{i}={pka}", ha="center", fontsize=8)

    ax.set_xlim(pH_min, pH_max)
    ax.set_ylim(0, 1.1)
    ax.set_xlabel("pH")
    ax.set_ylabel("分率 (alpha)")
    ax.set_title(f"{name} 的物種分布圖", pad=18)
    ax.legend(loc="center right")
    ax.grid(alpha=0.3)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150)
    if show:
        plt.show()
    return fig


def plot_titration_curve(name, pKa_list, Ca, Va, Cb, num_points=600,
                         save_path=None, show=True):
    """繪製滴定曲線（pH vs 強鹼體積 mL），並標示當量點、半當量點與緩衝區間。"""
    from analysis import (titration_curve, equivalence_volumes,
                          half_equivalence_volumes, pH_at)

    Vb, pH = titration_curve(pKa_list, Ca, Va, Cb, num_points=num_points)
    veq = equivalence_volumes(pKa_list, Ca, Va, Cb)
    vhalf = half_equivalence_volumes(pKa_list, Ca, Va, Cb)

    fig, ax = plt.subplots(figsize=(8, 5))

    # 緩衝區間：pKa ± 1 的 pH 範圍（淡色水平帶）
    for pka in pKa_list:
        ax.axhspan(pka - 1, pka + 1, color="tab:green", alpha=0.08)

    ax.plot(Vb * 1000, pH, color="tab:blue", linewidth=2, label="滴定曲線")

    for k, v in enumerate(vhalf, start=1):
        if v <= Vb.max():
            y = pH_at(Vb, pH, v)
            ax.plot(v * 1000, y, "o", color="tab:green", markersize=7,
                    label="半當量點" if k == 1 else None)
            ax.annotate(f"pH={y:.2f}", (v * 1000, y), textcoords="offset points",
                        xytext=(8, -14), fontsize=8, color="tab:green")

    for k, v in enumerate(veq, start=1):
        if v <= Vb.max():
            y = pH_at(Vb, pH, v)
            ax.plot(v * 1000, y, "s", color="tab:red", markersize=7,
                    label="當量點" if k == 1 else None)
            ax.annotate(f"pH={y:.2f}", (v * 1000, y), textcoords="offset points",
                        xytext=(8, -14), fontsize=8, color="tab:red")

    ax.set_xlabel("加入強鹼體積 (mL)")
    ax.set_ylabel("pH")
    ax.set_ylim(0, 14)
    ax.set_title(f"{name}（{Ca} M, {Va * 1000:.0f} mL）以 {Cb} M NaOH 滴定")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150)
    if show:
        plt.show()
    return fig


def plot_buffer_capacity(name, pKa_list, C, save_path=None, show=True):
    """繪製緩衝容量 beta 隨 pH 的變化，並標出各 pKa。"""
    from analysis import buffer_capacity

    pH = np.linspace(0, 14, 1000)
    total = buffer_capacity(pH, pKa_list, C, include_water=True)
    acid = buffer_capacity(pH, pKa_list, C, include_water=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(pH, total, color="tab:blue", linewidth=2,
            label="總緩衝容量（含 H+、OH-，過大處截斷）")
    ax.plot(pH, acid, color="tab:orange", linewidth=2, linestyle="--", label="酸本身的貢獻")

    # 強酸、強鹼區 H⁺/OH⁻ 的貢獻極大，會把酸的緩衝峰壓扁，所以 y 軸只取到酸最大值的 2.2 倍
    top = 2.2 * acid.max()
    ax.set_ylim(0, top)
    for i, pka in enumerate(pKa_list, start=1):
        ax.axvline(pka, color="gray", linestyle=":", linewidth=1)
        ax.text(pka, top * 0.98, f"pKa{i}={pka}", ha="center",
                va="top", fontsize=8, backgroundcolor="white")

    ax.set_xlim(0, 14)
    ax.set_xlabel("pH")
    ax.set_ylabel("緩衝容量 β (mol/L 每 pH 單位)")
    ax.set_title(f"{name}（{C} M）的緩衝容量")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.88))
    ax.grid(alpha=0.3)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150)
    if show:
        plt.show()
    return fig


def plot_approximation_errors(name, pKa_list, c_min=1e-6, c_max=1.0, num=25,
                              tol=0.05, save_path=None, show=True):
    """繪製各近似法的 pH 誤差（近似 − 精確）隨濃度的變化。"""
    from analysis import approximation_errors

    conc = np.logspace(np.log10(c_min), np.log10(c_max), num)
    errors = approximation_errors(pKa_list, conc)

    labels = {
        "sqrt": "近似 1：[H+] = √(Ka1*C)（初始 pH）",
        "quadratic": "近似 2：解二次方程式，只計第一級（初始 pH）",
        "amphiprotic": "近似 3：(pKa1 + pKa2)/2（第一當量點）",
    }

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.axhspan(-tol, tol, color="tab:green", alpha=0.15, label=f"誤差 <= {tol} pH")
    for key, err in errors.items():
        ax.plot(conc, err, marker="o", markersize=3, linewidth=1.8, label=labels[key])

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("酸的濃度 (M)")
    ax.set_ylabel("pH 誤差（近似 - 精確）")
    ax.set_title(f"{name}：近似法的誤差")
    ax.legend(fontsize=8, loc="best")
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150)
    if show:
        plt.show()
    return fig


def plot_convergence(name, pKa_list, Ca, Va, Cb, save_path=None, show=True):
    """左：單一點的逐步誤差（對數圖）；右：整條滴定曲線上各點所需迭代次數。"""
    from analysis import (convergence_comparison, iteration_counts,
                          equivalence_volumes)

    veq1 = equivalence_volumes(pKa_list, Ca, Va, Cb)[0]
    point = 0.5 * veq1                                   # 第一半當量點
    err_b, err_n, _ = convergence_comparison(pKa_list, Ca, Va, Cb, point)

    Vb_range = np.linspace(0.0, (len(pKa_list) + 0.5) * veq1, 80)
    it_b, it_n = iteration_counts(pKa_list, Ca, Va, Cb, Vb_range)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    ax1.semilogy(range(1, len(err_b) + 1), err_b, "o-", markersize=3, label="二分法")
    ax1.semilogy(range(1, len(err_n) + 1), err_n, "s-", markersize=4, label="牛頓法")
    ax1.set_xlabel("迭代次數")
    ax1.set_ylabel("|近似值 − 根|（pH）")
    ax1.set_title(f"收斂速度（Vb = {point * 1000:.1f} mL）")
    ax1.legend()
    ax1.grid(alpha=0.3, which="both")

    ax2.plot(Vb_range * 1000, it_b, label="二分法")
    ax2.plot(Vb_range * 1000, it_n, label="牛頓法")
    ax2.set_xlabel("加入強鹼體積 (mL)")
    ax2.set_ylabel("所需迭代次數")
    ax2.set_title(f"{name}：整條滴定曲線上的迭代次數")
    ax2.set_ylim(0, None)
    ax2.legend()
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    if show:
        plt.show()
    return fig
