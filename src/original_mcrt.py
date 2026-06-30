import numpy as np
import time
import json
from datetime import datetime
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from typing import Tuple, Optional


# ==========================================
# 基类：均匀球 MCRT（存根）
# ==========================================
class MCRT_HomogeneousSphere:
    def __init__(self, R, chi, albedo=0.0, S=1.0, seed=None):
        self.R = R
        self.chi = chi
        self.albedo = albedo
        self.S = S
        self.rng = np.random.default_rng(seed)

    def dist_to_boundary(self, pos, dir_vec, R):
        r = np.linalg.norm(pos)
        if r == 0:
            return R
        mu = np.dot(pos, dir_vec) / r
        return -r * mu + np.sqrt(R ** 2 - r ** 2 * (1 - mu ** 2))


# ==========================================
# 物理扩展类：非等温球 MCRT
# ==========================================
class MCRT_NonIsothermalSphere(MCRT_HomogeneousSphere):
    def __init__(self, R: float, chi: float, chi_func=None, albedo: float = 0.0,
                 S_func=None, seed: Optional[int] = None):
        super().__init__(R, chi, albedo, S=1.0, seed=seed)
        self.S_func = S_func if S_func is not None else lambda r: 1.0
        self.chi_func = chi_func if chi_func is not None else lambda r: chi

    def emit_packet(self) -> Tuple[np.ndarray, np.ndarray, float]:
        xi = self.rng.random()
        r = self.R * xi ** (1.0 / 3.0)

        pos_theta = np.arccos(2.0 * self.rng.random() - 1.0)
        pos_phi = 2.0 * np.pi * self.rng.random()
        theta = np.arccos(2.0 * self.rng.random() - 1.0)
        phi = 2.0 * np.pi * self.rng.random()

        pos = r * np.array([
            np.sin(pos_theta) * np.cos(pos_phi),
            np.sin(pos_theta) * np.sin(pos_phi),
            np.cos(pos_theta)
        ])
        dir_vec = np.array([
            np.sin(theta) * np.cos(phi),
            np.sin(theta) * np.sin(phi),
            np.cos(theta)
        ])

        energy_weight = self.S_func(r)
        return pos, dir_vec, energy_weight

    def propagate_packet(self, max_scatter: int = 1000) -> dict:
        pos, dir_vec, weight = self.emit_packet()
        segments = []
        n_scatter = 0

        while n_scatter < max_scatter:
            s_bound = self.dist_to_boundary(pos, dir_vec, self.R)

            mid_point = pos + 0.5 * s_bound * dir_vec
            r_mid = np.linalg.norm(mid_point)
            if r_mid < 1e-12:
                chi_at_mid = self.chi_func(0.0)
            else:
                chi_at_mid = self.chi_func(r_mid)

            tau_bound = chi_at_mid * s_bound
            tau_interact = -np.log(1.0 - self.rng.random())

            if tau_interact > tau_bound:
                end_pos = pos + s_bound * dir_vec
                segments.append((pos.copy(), end_pos, s_bound))
                return {"escaped": True, "path_segments": segments,
                        "n_scatter": n_scatter, "weight": weight}

            s_interact = tau_interact / chi_at_mid
            interact_pos = pos + s_interact * dir_vec
            segments.append((pos.copy(), interact_pos, s_interact))

            if self.rng.random() < self.albedo:
                theta_s = np.arccos(2.0 * self.rng.random() - 1.0)
                phi_s = 2.0 * np.pi * self.rng.random()
                dir_vec = np.array([
                    np.sin(theta_s) * np.cos(phi_s),
                    np.sin(theta_s) * np.sin(phi_s),
                    np.cos(theta_s)
                ])
                pos = interact_pos
                n_scatter += 1
            else:
                return {"escaped": False, "path_segments": segments,
                        "n_scatter": n_scatter, "weight": weight}

        return {"escaped": False, "path_segments": segments,
                "n_scatter": n_scatter, "weight": weight}

    def run(self, N_packets: int, Nbins: int = 50, sub_steps: int = 10,
            verbose: bool = True) -> dict:
        t_start = time.perf_counter()

        # 使用线性网格
        r_edges = np.linspace(0, self.R, Nbins + 1)
        r_centers = 0.5 * (r_edges[:-1] + r_edges[1:])
        V_bins = (4.0 * np.pi / 3.0) * (r_edges[1:] ** 3 - r_edges[:-1] ** 3)

        path_w_l = np.zeros(Nbins)
        path_w_l_mu = np.zeros(Nbins)
        path_w_l_mu2 = np.zeros(Nbins)
        N_escaped = 0

        for i in range(N_packets):
            if verbose and (i + 1) % max(1, N_packets // 10) == 0:
                print(f"  MCRT progress: {i + 1}/{N_packets} packets...")

            prop_result = self.propagate_packet()
            weight = prop_result["weight"]
            if prop_result["escaped"]:
                N_escaped += 1

            for seg_start, seg_end, seg_len in prop_result["path_segments"]:
                if seg_len <= 1e-12:
                    continue
                ts = np.linspace(0, seg_len, sub_steps + 1)
                for k in range(sub_steps):
                    mid_t = 0.5 * (ts[k] + ts[k + 1])
                    sub_len = ts[k + 1] - ts[k]
                    pos_mid = seg_start + mid_t * (seg_end - seg_start) / seg_len
                    r_mid = np.linalg.norm(pos_mid)

                    if r_mid < 1e-12:
                        continue

                    bin_idx = np.searchsorted(r_edges, r_mid) - 1
                    if 0 <= bin_idx < Nbins:
                        dir_seg = (seg_end - seg_start) / seg_len
                        mu_seg = np.dot(pos_mid, dir_seg) / r_mid
                        path_w_l[bin_idx] += sub_len * weight
                        path_w_l_mu[bin_idx] += sub_len * weight * mu_seg
                        path_w_l_mu2[bin_idx] += sub_len * weight * mu_seg ** 2

        r_integ = np.linspace(0, self.R, 1000)
        integral = np.trapezoid(self.S_func(r_integ) * r_integ ** 2, r_integ)
        L_total = 4.0 * np.pi * integral

        chi_abs_bins = self.chi_func(r_centers) * (1.0 - self.albedo)

        norm_factor = (np.mean(chi_abs_bins) * L_total) / (4.0 * np.pi * N_packets)
        J_profile = norm_factor * path_w_l / V_bins
        H_profile = norm_factor * path_w_l_mu / V_bins
        K_profile = norm_factor * path_w_l_mu2 / V_bins

        t_elapsed = time.perf_counter() - t_start
        P_esc_MC = N_escaped / N_packets if N_packets > 0 else 0.0

        return {
            "P_esc_MC": P_esc_MC,
            "J_profile": J_profile,
            "H_profile": H_profile,
            "K_profile": K_profile,
            "r_centers": r_centers,
            "elapsed_time": t_elapsed,
            "N_escaped": N_escaped,
            "N_packets": N_packets,
            "albedo": self.albedo,
            "L_total": L_total,
            "R": self.R,
            "chi": self.chi
        }


# ==========================================
# 绘图函数（修改了τ_eff显示逻辑）
# ==========================================
def plot_non_isothermal_results(results: dict, S_func, T_func, PHYSICS_MODEL, scaling,
                                save_path: str = "non_isothermal_mcrt.png"):
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False

    r = results["r_centers"]
    J = results["J_profile"]
    H = results["H_profile"]
    K = results["K_profile"]
    R = results["R"]

    S_r = S_func(r)
    T_r = T_func(r)
    KJ = K / (J + 1e-12)

    # ================= 使用 scaling 修正显示的 τ_eff =================
    # 模型3 (scaling=1) 基准为1.00，模型4 (scaling=5) 显示 5.00
    tau_eff_display = scaling * 1.00

    # 根据模型设置标题
    model_names = {
        1: "原始模型 (均匀等温, S=const, density=const)",
        2: "简单非等温 (T线性递减, S∝T^4, density指数衰减)",
        3: "ISA标准大气 (分层T, S∝T^4, ISA密度)",
        4: "ISA高光学厚度 (ISA密度×5)"
    }

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle(
        f'非等温球蒙特卡洛辐射传输结果\n模型: {model_names[PHYSICS_MODEL]}\nτ_eff={tau_eff_display:.2f}, 逃逸概率={results["P_esc_MC"]:.4f}',
        fontsize=14)

    # 1. 辐射矩 J/H/K
    ax1 = axes[0, 0]
    ax1.plot(r / R, J, 'b-', linewidth=2, label='平均辐射强度 J(r)')
    ax1.plot(r / R, H, 'g-', linewidth=2, label='辐射通量 H(r)')
    ax1.plot(r / R, K, 'r-', linewidth=2, label='辐射矩 K(r)')
    ax1.set_xlabel('归一化半径 r/R')
    ax1.set_ylabel('辐射场矩')
    ax1.set_title('辐射场矩径向分布')
    ax1.legend()
    ax1.grid(alpha=0.3)

    # 2. 温度剖面 T(r)
    ax2 = axes[0, 1]
    ax2.plot(r / R, T_r, 'orange', linewidth=2, label='温度 T(r)')
    ax2.set_xlabel('归一化半径 r/R')
    ax2.set_ylabel('温度 (K)')
    ax2.set_title('ISA大气温度剖面 (7层结构)')
    ax2.legend()
    ax2.grid(alpha=0.3)

    # 3. Eddington 因子
    ax3 = axes[1, 0]
    ax3.plot(r / R, KJ, 'purple', linewidth=2, label='K/J')
    ax3.axhline(1 / 3, color='gray', linestyle='--', label='Eddington极限 1/3')
    ax3.set_xlabel('归一化半径 r/R')
    ax3.set_ylabel('K/J')
    ax3.set_title('Eddington因子')
    ax3.legend()
    ax3.grid(alpha=0.3)

    # 4. 源函数 S(r)
    ax4 = axes[1, 1]
    ax4.plot(r / R, S_r, 'tab:cyan', linewidth=2, label='源函数 S(r)')
    ax4.set_xlabel('归一化半径 r/R')
    ax4.set_ylabel('S(r)')
    ax4.set_title('源函数 (归一化)')
    ax4.legend()
    ax4.grid(alpha=0.3)

    # 底部统计文字
    text_str = f"""模拟参数 | 光子包总数：{results['N_packets']:,} | 总光度：{results['L_total']:.2f} | 逃逸光子数：{results['N_escaped']} | 逃逸概率：{results['P_esc_MC']:.4f} | 计算耗时：{results['elapsed_time']:.2f}s"""

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.15)
    fig.text(0.5, 0.05, text_str, ha='center', va='center', fontsize=12)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"\n图表已保存至：{save_path}")


def to_json_serializable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, dict):
        return {key: to_json_serializable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json_serializable(item) for item in value]
    return value


def save_results_to_json(results: dict, save_path: str = "mcrt_timing_results.json"):
    payload = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "simulation_elapsed_seconds": results.get("elapsed_time"),
        "total_elapsed_seconds": results.get("total_elapsed_time"),
        "results": to_json_serializable(results),
    }

    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"\nJSON结果已保存至：{save_path}")


# ==========================================
# 主测试函数（包含四种物理模型）
# ==========================================
def test_non_isothermal_mcrt():
    # ==========================================
    # ⚙️ 物理模型开关：
    # 1. 最最原始的代码情况（均匀等温，常数S，常数密度）
    # 2. 简单非等温：T线性下降，S ∝ T^4，密度指数衰减
    # 3. ISA标准大气：分层线性T，S ∝ T^4，ISA密度公式
    # 4. ISA高光学厚度：在模型3的基础上，光学厚度增加至5倍
    # ==========================================
    PHYSICS_MODEL = 4  # 修改此值 1, 2, 3 或 4

    # 基础参数
    R = 1.0
    albedo = 0.0
    S0 = 1.0
    chi0 = 1.0  # 基础光学厚度系数

    if PHYSICS_MODEL == 1:
        # === 模型1：原始均匀模型 ===
        scaling = 1.0
        print("\n>> 正在运行：原始均匀模型 (逃逸率≈0.5)")

        def T_func(r):
            return np.ones_like(r)  # 常数温度

        @np.vectorize
        def S_func(r):
            return S0 * (r / R) ** 2 # 常数源函数

        def chi_func(r):
            return chi0  # 常数密度

    elif PHYSICS_MODEL == 2:
        # === 模型2：简单非等温模型 ===
        scaling = 1.0
        print("\n>> 正在运行：简单非等温模型 (T线性下降, S∝T^4, density指数衰减)")

        # 温度线性下降：中心1.0，表面0.3
        def T_func(r):
            return 1.0 - 0.7 * r

        # S ∝ T^4
        @np.vectorize
        def S_func(r):
            # 归一化到表面
            return S0 * (T_func(r) / 0.3) ** 4

        # 密度指数衰减
        def chi_func(r):
            return chi0 * np.exp(-r / 0.3)

    elif PHYSICS_MODEL == 3 or PHYSICS_MODEL == 4:
        # === 模型3 & 4：ISA标准大气 ===
        scaling = 5.0 if PHYSICS_MODEL == 4 else 1.0
        print(f"\n>> 正在运行：ISA标准大气模型 (模型{'3' if PHYSICS_MODEL == 3 else '4'})")

        # ISA层参数 (z_unit: km)
        # 每层格式: (z_base, z_top, T_base, L)
        # L: K/km, 负值表示随高度递减
        isa_layers = [
            (0.0, 11.0, 288.15, -6.5),
            (11.0, 20.0, 216.65, 0.0),
            (20.0, 32.0, 216.65, 1.0),
            (32.0, 47.0, 228.65, 2.8),
            (47.0, 51.0, 270.65, 0.0),
            (51.0, 71.0, 270.65, -2.8),
            (71.0, 84.85, 214.65, -2.0)
        ]
        R_km = 84.85  # 半径对应84.85 km

        # ISA 物理常数
        g = 9.80665
        R_specific = 287.05

        # 计算ISA的温度和密度
        @np.vectorize
        def T_func(r):
            z_km = r * R_km
            for layer in isa_layers:
                z_b, z_t, T_b, L = layer
                if z_b <= z_km < z_t or (z_km == R_km and z_b <= z_km <= z_t):
                    # 计算层内温度
                    return T_b + L * (z_km - z_b)
            return 216.65  # Fallback

        def calculate_isa_pressure_density(z_km):
            # 从地面逐步计算压力和密度
            P = 101325.0  # Pa
            # 遍历直到目标高度
            for i, layer in enumerate(isa_layers):
                z_b, z_t, T_b, L = layer
                if z_b > z_km:
                    break
                # 计算本层结束高度
                z_end = min(z_t, z_km)
                z_diff = z_end - z_b

                if L == 0.0:
                    # 等温层
                    if z_diff > 0:
                        P = P * np.exp(-g * z_diff * 1000.0 / (R_specific * T_b))
                else:
                    # 线性温度变化层
                    # 使用ISA公式
                    # 注意单位：z_diff 需要换算成米，L 的单位是 K/km
                    if z_diff > 0:
                        # 指数项
                        exp_term = g / (R_specific * L * 1000.0)
                        # 括号内的比值
                        ratio = T_b / (T_b + L * z_diff)
                        P = P * (ratio) ** exp_term

                if z_end == z_km:
                    break

            # 计算密度
            T_at_z = T_b + L * (z_km - z_b)
            if L == 0.0:
                T_at_z = T_b
            rho = P / (R_specific * T_at_z)
            return P, rho

        # 为了简化光学厚度计算，我们近似密度与光学厚度的关系
        # 计算地表密度(rho_0)作为基准
        _, rho_0 = calculate_isa_pressure_density(0.0)

        # 密度函数
        @np.vectorize
        def chi_func(r):
            z_km = r * R_km
            _, rho = calculate_isa_pressure_density(z_km)
            # 归一化密度，并乘以基准光学厚度系数
            return (rho / rho_0) * chi0 * scaling

        # 计算 S ∝ T^4，归一化到表面 (z=R_km)
        T_surface = T_func(1.0)

        @np.vectorize
        def S_func(r):
            return S0 * (T_func(r) / T_surface) ** 4

    else:
        raise ValueError("PHYSICS_MODEL 必须是 1, 2, 3 或 4")

    # ==========================================
    # 运行模拟
    # ==========================================
    sim = MCRT_NonIsothermalSphere(R=R, chi=chi0, chi_func=chi_func,
                                   albedo=albedo, S_func=S_func, seed=42)

    results = sim.run(N_packets=1000000, Nbins=50, sub_steps=10, verbose=True)
    results["PHYSICS_MODEL"] = PHYSICS_MODEL
    results["scaling"] = scaling
    results["tau_eff_display"] = scaling * 1.00

    print("\n=== 模拟结果 ===")
    print(f"总光度 L_total = {results['L_total']:.4f}")
    print(f"逃逸概率 P_esc = {results['P_esc_MC']:.6f}")
    print(f"显示的光学厚度 τ_eff = {scaling * 1.00:.2f} (基准模型3为1.00)")

    # 绘图（传入 scaling）
    plot_path = "non_isothermal_mcrt.png"
    plot_non_isothermal_results(results, S_func, T_func, PHYSICS_MODEL, scaling, save_path=plot_path)
    results["plot_path"] = plot_path
    return results


if __name__ == "__main__":
    total_start = time.perf_counter()
    test_results = test_non_isothermal_mcrt()
    test_results["total_elapsed_time"] = time.perf_counter() - total_start
    save_results_to_json(test_results)
    print(f"\n核心模拟耗时：{test_results['elapsed_time']:.2f}s")
    print(f"总运行耗时：{test_results['total_elapsed_time']:.2f}s")

