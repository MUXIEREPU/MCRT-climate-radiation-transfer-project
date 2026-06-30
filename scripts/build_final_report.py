# -*- coding: utf-8 -*-
import csv
import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPORT = ROOT / "report"
ASSETS = REPORT / "assets"
FIGURES = ROOT / "figures"
ASSETS.mkdir(parents=True, exist_ok=True)


def load_json(path):
    path = Path(path)
    if not path.is_absolute():
        path = DATA / path
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def copy_assets():
    if (FIGURES / "non_isothermal_mcrt.png").exists():
        shutil.copyfile(FIGURES / "non_isothermal_mcrt.png", ASSETS / "part4_non_isothermal_mcrt.png")


def load_cache_rows():
    cache_path = DATA / "cache_profile_summary.csv"
    if not cache_path.exists():
        cache_path = Path(r"C:\Temp\mcrt_cache_profile\summary.csv")
    if not cache_path.exists():
        return []

    rows = list(csv.DictReader(cache_path.open(encoding="utf-8-sig")))
    by_key = {(row["Counter"], row["Label"]): row for row in rows}
    cache_rows = []
    for counter in ["CacheMisses", "LLCMisses", "LLCReference"]:
        original = by_key.get((counter, "original"))
        optimized = by_key.get((counter, "optimized"))
        if original and optimized:
            original_weight = float(original["PythonProfileWeight"])
            optimized_weight = float(optimized["PythonProfileWeight"])
            cache_rows.append(
                (
                    counter,
                    original_weight,
                    optimized_weight,
                    original_weight / optimized_weight,
                )
            )
    return cache_rows


def make_charts(original, optimized, cache_rows):
    original_core = float(original["simulation_elapsed_seconds"])
    optimized_core = float(optimized["simulation_elapsed_seconds"])
    speedup_core = original_core / optimized_core

    plt.rcParams.update({"font.size": 11, "axes.unicode_minus": False})

    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=180)
    values = [original_core, optimized_core]
    bars = ax.bar(["Original", "Optimized"], values, color=["#4C78A8", "#F58518"], width=0.52)
    ax.set_yscale("log")
    ax.set_ylabel("Core simulation time (s, log scale)")
    ax.set_title("Runtime comparison for 1,000,000 photon packets")
    ax.grid(axis="y", alpha=0.25, which="both")
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value * 1.18, f"{value:.3g}s", ha="center")
    ax.text(
        0.5,
        max(values) * 0.17,
        f"Speedup = {speedup_core:.1f}x",
        ha="center",
        va="center",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(ASSETS / "part4_runtime_comparison.png", bbox_inches="tight")
    plt.close(fig)

    if cache_rows:
        fig, ax = plt.subplots(figsize=(7.0, 4.0), dpi=180)
        x = np.arange(len(cache_rows))
        width = 0.34
        original_weights = [row[1] for row in cache_rows]
        optimized_weights = [row[2] for row in cache_rows]
        ax.bar(x - width / 2, original_weights, width, label="Original", color="#4C78A8")
        ax.bar(x + width / 2, optimized_weights, width, label="Optimized", color="#F58518")
        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels([row[0] for row in cache_rows])
        ax.set_ylabel("PMC profile weight (log scale)")
        ax.set_title("Cache-related hardware counter samples")
        ax.grid(axis="y", alpha=0.25, which="both")
        ax.legend(frameon=False)
        for idx, row in enumerate(cache_rows):
            ax.text(idx, max(row[1], row[2]) * 1.12, f"{row[3]:.1f}x lower", ha="center", fontsize=9)
        fig.tight_layout()
        fig.savefig(ASSETS / "part4_cache_profile.png", bbox_inches="tight")
        plt.close(fig)


def fmt(value, digits=3):
    return f"{value:.{digits}f}"


def build_preamble():
    return r"""\documentclass[UTF8,a4paper,11pt]{ctexart}
\usepackage[margin=2.05cm]{geometry}
\usepackage{graphicx}
\usepackage{subcaption}
\usepackage{booktabs}
\usepackage{array}
\usepackage{float}
\usepackage{amsmath,amssymb,bm}
\usepackage{enumitem}
\usepackage{hyperref}
\usepackage{caption}
\usepackage{placeins}
\setmainfont{Times New Roman}
\hypersetup{colorlinks=true, linkcolor=blue, urlcolor=blue}
\graphicspath{{./}{assets/}}

\setlength{\parindent}{2em}
\setlength{\parskip}{0.18em}
\setlength{\floatsep}{7pt plus 2pt minus 2pt}
\setlength{\textfloatsep}{8pt plus 2pt minus 2pt}
\setlength{\intextsep}{7pt plus 2pt minus 2pt}
\setlist{nosep}
\captionsetup{font=small, labelfont=bf}
\renewcommand{\topfraction}{0.92}
\renewcommand{\bottomfraction}{0.85}
\renewcommand{\textfraction}{0.06}
\renewcommand{\floatpagefraction}{0.78}
\raggedbottom

\title{\bfseries 基于蒙特卡洛辐射传输与灰体大气模型的\\大气辐射特征对比研究}
\author{宋梦绮 \quad 李思衡 \quad 胡逸平 \quad 穆谢热普·艾力\\上海交通大学海洋学院}
\date{2026年6月}

\begin{document}
\maketitle

\begin{abstract}
本文围绕灰体大气模型与蒙特卡洛辐射传输（Monte Carlo Radiative Transfer, MCRT）展开对比研究。报告首先建立统一的辐射传输问题与评价指标，然后在均匀等温球体基准模型中比较灰体解析结果与 MCRT 结果，进一步讨论非等温及 ISA 标准大气结构中的 MCRT 表现。最后，针对原始 Python 程序中的三层循环、路径分段和缓存访问问题进行优化，并用运行时间与硬件性能计数器采样结果评价优化效果。
\end{abstract}

"""


def build_part1():
    return r"""\section{研究思路与方法框架}

辐射传输过程描述电磁辐射在介质中的传播、吸收、发射与散射，是大气辐射和气候学中的基础问题；经典推导可参考 Chandrasekhar、Rybicki 和 Lightman 等教材 \cite{chandrasekhar1960,rybicki1979}，大气辐射背景可参考 Goody 与 Yung \cite{goody1989}。一般形式的辐射传输方程可写为
\begin{equation}
\frac{dI_\nu}{ds}=-\chi_\nu I_\nu+\eta_\nu ,
\end{equation}
其中 $I_\nu$ 为单色辐射强度，$\chi_\nu$ 为消光系数，$\eta_\nu$ 为发射系数。在灰体近似和局部热动平衡条件下，若源函数 $S$ 与频率无关，方程可简化为
\begin{equation}
\frac{dI}{ds}=-\chi I+\chi S .
\end{equation}
灰体模型的优势是结构清晰、计算效率高，适合作为基准解，在气候系统的理想化分析中也经常作为入门模型 \cite{goody1989,pierrehumbert2010}；MCRT 则将辐射能量离散为大量 photon packets，通过随机抽样追踪传播和相互作用过程，更适合处理复杂几何、非均匀介质和散射问题，但需要面对统计噪声和较高计算成本 \cite{lucy2005,noebauer2019}。

\subsection{统一物理条件}

为保证两类方法可以直接比较，本研究首先设定统一的基准系统：均匀等温球体、局部热动平衡、纯吸收介质和空间常数消光系数。该设定同时满足解析求解和数值模拟的可行性，避免由于初始假设差异引入额外系统误差。后续比较主要关注逃逸概率、辐射矩 $J,H,K$ 及 Eddington 因子 $K/J$。

对于半径为 $R$ 的球体，若光线从半径 $r$ 处沿方向余弦 $\mu=\cos\theta$ 传播，到边界的几何距离为
\begin{equation}
s_{\rm b}(r,\mu)=-r\mu+\sqrt{R^2-r^2(1-\mu^2)} .
\end{equation}
纯吸收灰体情形下，形式解为
\begin{equation}
I(r,\mu)=S\left[1-\exp\left(-\chi s_{\rm b}(r,\mu)\right)\right].
\end{equation}
辐射场的前三个角矩定义为
\begin{equation}
J(r)=\frac12\int_{-1}^{1}I(r,\mu)\,d\mu,\quad
H(r)=\frac12\int_{-1}^{1}I(r,\mu)\mu\,d\mu,\quad
K(r)=\frac12\int_{-1}^{1}I(r,\mu)\mu^2\,d\mu .
\end{equation}
相应地，角度平均逃逸概率和体平均逃逸概率为
\begin{equation}
P_{\rm esc}(r)=\frac12\int_{-1}^{1}\exp[-\chi s_{\rm b}(r,\mu)]\,d\mu,\quad
\langle P_{\rm esc}\rangle=\frac{3}{R^3}\int_0^R P_{\rm esc}(r)r^2\,dr .
\end{equation}

\subsection{MCRT 随机抽样}

在 MCRT 中，球内均匀发射可通过 $r=R\xi^{1/3}$ 抽样，其中 $\xi\sim U(0,1)$。单次相互作用光深由
\begin{equation}
\tau_{\rm interact}=-\ln(1-\xi)
\end{equation}
给出，边界光深为
\begin{equation}
\tau_{\rm boundary}=\chi s_{\rm b}(\bm r,\bm n).
\end{equation}
若 $\tau_{\rm interact}>\tau_{\rm boundary}$，photon packet 逃逸；否则在介质内发生相互作用。为了估计空间辐射场，本研究还使用路径长度估计器，将 photon packet 在各径向壳层中的路径贡献累加到 $J,H,K$。这一方法把微观随机传播过程与宏观辐射矩联系起来，是后续代码实现、真实大气建模和性能优化的共同基础。

"""


def build_part2():
    return r"""\section{均匀球体基准模型与灰体对比}

在基准实验中取 $R=1$、$\chi=1$、$S=1$，即参考光学深度 $\tau=\chi R=1$，并设置散射反照率 $\omega=0$。灰体模型给出确定性的积分参考解，MCRT 则通过大量 photon packets 统计逃逸概率与辐射矩。该部分的目的不是构造复杂大气，而是验证代码是否能在最简单、可检验的场景下复现解析趋势。

\begin{figure}[!htbp]
\centering
\begin{subfigure}{0.48\linewidth}
\includegraphics[width=\linewidth]{assets/part2_fig1.png}
\caption{逃逸概率}
\end{subfigure}
\hfill
\begin{subfigure}{0.48\linewidth}
\includegraphics[width=\linewidth]{assets/part2_fig2.png}
\caption{平均辐射强度 $J$}
\end{subfigure}
\caption{灰体模型与 MCRT 在均匀球体中的基准对比。MCRT 的体平均逃逸概率约为 $0.529$，与灰体参考值 $0.527$ 接近。}
\end{figure}

\begin{figure}[!htbp]
\centering
\begin{subfigure}{0.48\linewidth}
\includegraphics[width=\linewidth]{assets/part2_fig3.png}
\caption{Eddington flux $H$}
\end{subfigure}
\hfill
\begin{subfigure}{0.48\linewidth}
\includegraphics[width=\linewidth]{assets/part2_fig4.png}
\caption{Eddington 因子 $K/J$}
\end{subfigure}
\caption{辐射矩空间分布对比。除靠近球面处统计噪声更明显外，MCRT 与灰体解在主体区域保持一致。}
\end{figure}

结果表明，在均匀球体和纯吸收条件下，MCRT 能较好复现灰体模型给出的逃逸概率、平均强度和辐射各向异性。边界附近的偏差主要来自有限 photon packets 下的统计波动：越靠近表面，参与该区域路径长度估计的有效样本越少，$H$ 与 $K/J$ 对角度分布又更敏感，因此噪声更容易放大。

\begin{figure}[!htbp]
\centering
\begin{subfigure}{0.48\linewidth}
\includegraphics[width=\linewidth]{assets/part2_fig5.png}
\caption{逃逸概率收敛}
\end{subfigure}
\hfill
\begin{subfigure}{0.48\linewidth}
\includegraphics[width=\linewidth]{assets/part2_fig8.png}
\caption{光学深度扫描}
\end{subfigure}
\caption{MCRT 的统计收敛与光学深度响应。随 photon packets 数量增加，逃逸概率围绕灰体参考值收敛；随光学深度增大，逃逸概率单调降低。}
\end{figure}

光学深度扫描进一步说明，MCRT 不只在 $\tau=1$ 的参考点有效，也能复现从光学薄到光学厚条件下的整体趋势。当 $\tau$ 较大时，逃逸事件减少，给定样本数下的相对误差会增加，因此真实大气或高光学厚度模拟通常需要更多 photon packets 或更高效的估计器。

"""


def build_part3():
    return r"""\section{真实大气结构中的 MCRT 应用}

在完成均匀球体验证后，模型被扩展到非等温和 ISA 标准大气结构。此时源函数、密度和消光能力都可以随半径变化，MCRT 的优势开始显现：只要能够给出局部介质性质，photon packet 的传播和相互作用仍可按同一套随机过程处理。

\begin{table}[!htbp]
\centering
\caption{三种非均匀大气模型的主要结果对比}
\small
\begin{tabular}{p{3.0cm}p{4.5cm}p{2.3cm}p{4.5cm}}
\toprule
模型 & 核心设定 & 逃逸概率 & 主要现象 \\
\midrule
简单非等温 & 温度线性下降，密度指数衰减 & 约 $90.2\%$ & 光学薄，边界处 $K/J$ 噪声尖峰明显 \\
ISA 标准大气 & 温度和密度采用 ISA 垂直结构 & 约 $85.2\%$ & 辐射场响应温度层结，但局部统计噪声仍较强 \\
ISA 高光学厚度 & 在 ISA 结构上整体提高有效光学厚度 & 约 $52.4\%$ & 逃逸受抑制，$K/J$ 从近各向同性向表面定向性平滑过渡 \\
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[!htbp]
\centering
\includegraphics[width=0.82\linewidth]{assets/part3_fig1.png}
\caption{简单非等温模型结果。高逃逸概率说明该模型整体较为光学薄，边界处辐射矩容易受统计噪声影响。}
\end{figure}

\begin{figure}[!htbp]
\centering
\begin{subfigure}{0.49\linewidth}
\includegraphics[width=\linewidth]{assets/part3_fig2.png}
\caption{ISA 标准大气}
\end{subfigure}
\hfill
\begin{subfigure}{0.49\linewidth}
\includegraphics[width=\linewidth]{assets/part3_fig3.png}
\caption{ISA 高光学厚度}
\end{subfigure}
\caption{ISA 结构下的 MCRT 结果。提高光学厚度后，逃逸概率下降，Eddington 因子分布更加平滑，说明多次相互作用增强了内部辐射场的各向同性。}
\end{figure}

这组三个实验显示，温度和密度结构会显著改变平均辐射强度、通量和 Eddington 因子的径向分布。简单非等温模型中，大量 photon packets 能够直接逃逸，导致边界附近矩估计不稳定；ISA 标准大气引入了更真实的温度层结，但在光学厚度不足时仍容易出现统计波动；ISA 高光学厚度模型则更接近辐射扩散情形，内部 $K/J$ 接近 $1/3$，靠近表面逐渐升高，符合从各向同性辐射场向外向辐射场过渡的物理图像。

"""


def build_part4(original, optimized, cache_rows):
    original_core = float(original["simulation_elapsed_seconds"])
    original_total = float(original["total_elapsed_seconds"])
    optimized_core = float(optimized["simulation_elapsed_seconds"])
    optimized_total = float(optimized["total_elapsed_seconds"])
    speedup_core = original_core / optimized_core
    original_pesc = float(original["results"]["P_esc_MC"])
    optimized_pesc = float(optimized["results"]["P_esc_MC"])
    l_total = float(optimized["results"]["L_total"])

    cache_table_rows = "".join(
        f"\\texttt{{{counter}}} & {orig:,.0f} & {opt:,.0f} & {ratio:.2f} \\\\ \n"
        for counter, orig, opt, ratio in cache_rows
    )
    cache_miss_reduction = cache_rows[0][3] if cache_rows else 0.0
    llc_miss_reduction = cache_rows[1][3] if len(cache_rows) > 1 else 0.0

    return rf"""\section{{模型优化与性能分析}}

原始程序的核心瓶颈来自三层 Python 循环：photon packet 循环、路径段循环和 \texttt{{sub\_steps}} 子步积分循环。当 photon packets 达到 $10^6$ 量级时，解释器开销、频繁的小数组访问以及跨 bin 累加会同时放大运行时间和缓存未命中风险。

\begin{{figure}}[!htbp]
\centering
\includegraphics[width=0.78\linewidth]{{assets/part4_substeps_diagram.png}}
\caption{{原始路径长度估计器中的 sub-stepping 思路。优化版本将这一步改为直线路径与径向球壳交点的解析计算。}}
\end{{figure}}

\subsection{{并行化与解析壳层积分}}

优化版本主要做了三件事。第一，利用 photon packets 之间相互独立的特点，将总样本拆分为多个 chunk，用多进程在不同 CPU 核心上并行处理；每个进程只写入局部累加数组，最后由主进程汇总。第二，在纯吸收情形下批量生成发射位置、传播方向、边界距离和相互作用光深，将逐包 Python 循环转移为 NumPy 向量化计算。第三，去掉固定 \texttt{{sub\_steps}} 切分，改为解析求解路径与各径向球壳的交点。

若路径段写作 $\bm x(s)=\bm p+s\bm n$，令 $q=\bm p\cdot\bm n$，$b^2=|\bm p|^2-q^2$，则
\begin{{equation}}
r^2(s)=b^2+(q+s)^2 .
\end{{equation}}
通过求解 $r(s)=r_i$ 和 $r(s)=r_{{i+1}}$，即可得到路径在第 $i$ 个径向壳层内的精确区间，并直接累加 $\Delta l$、$\int\mu ds$ 与 $\int\mu^2ds$。这既减少了最内层循环，也避免了固定子步近似带来的空间分配误差。

\subsection{{运行时间对比}}

在相同 ISA 高光学厚度模型、相同 $1,000,000$ 个 photon packets 和 50 个径向 bins 条件下，原始版本核心模拟耗时为 {original_core:.2f} s，优化版本为 {optimized_core:.3f} s，核心模拟加速比约为 {speedup_core:.1f} 倍。

\begin{{table}}[!htbp]
\centering
\caption{{原始版本与优化版本运行时间对比}}
\label{{tab:runtime}}
\begin{{tabular}}{{lccc}}
\toprule
程序版本 & 核心模拟时间/s & 总运行时间/s & 光子包数量 \\
\midrule
原始版本 & {original_core:.2f} & {original_total:.2f} & 1,000,000 \\
优化版本 & {optimized_core:.3f} & {optimized_total:.3f} & 1,000,000 \\
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{figure}}[!htbp]
\centering
\includegraphics[width=0.62\linewidth]{{assets/part4_runtime_comparison.png}}
\caption{{原始版本与优化版本核心模拟时间对比。纵轴采用对数坐标。}}
\end{{figure}}

\subsection{{Cache miss 分析}}

为了进一步评估内存访问效率，我们使用 Windows Performance Toolkit 中的 \texttt{{xperf}} 分别采集 \texttt{{CacheMisses}}、\texttt{{LLCMisses}} 和 \texttt{{LLCReference}} 三类硬件性能计数器。表 \ref{{tab:cache}} 中的数值为 Python 进程的 PMC profile weight，即采样权重，并非严格逐条累加的事件总数；但在相同采样方式下，它能反映两个程序缓存访问行为的相对差异。

\begin{{table}}[!htbp]
\centering
\caption{{xperf 缓存相关硬件计数器采样结果}}
\label{{tab:cache}}
\small
\begin{{tabular}}{{lrrr}}
\toprule
计数器 & 原始版本采样权重 & 优化版本采样权重 & 降低倍数 \\
\midrule
{cache_table_rows}\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{figure}}[!htbp]
\centering
\begin{{subfigure}}{{0.43\linewidth}}
\includegraphics[width=\linewidth]{{assets/part4_cache_hierarchy.png}}
\caption{{多级缓存含义}}
\end{{subfigure}}
\hfill
\begin{{subfigure}}{{0.53\linewidth}}
\includegraphics[width=\linewidth]{{assets/part4_cache_profile.png}}
\caption{{计数器采样权重}}
\end{{subfigure}}
\caption{{缓存相关分析。优化版本的 \texttt{{CacheMisses}} 采样权重降低约 {cache_miss_reduction:.2f} 倍，\texttt{{LLCMisses}} 降低约 {llc_miss_reduction:.2f} 倍。}}
\end{{figure}}

结果说明，优化并不只是使用更多 CPU 核心，而是在数据访问方式上也更友好：局部连续数组、批量计算和每个进程独立累加减少了原始版本中大量小步长、跨 bin、跨对象访问造成的缓存失效。优化前后逃逸概率分别为 {original_pesc:.6f} 和 {optimized_pesc:.6f}，差值约为 {abs(original_pesc - optimized_pesc):.6f}；总光度 $L_{{\rm total}}$ 保持在约 {l_total:.4f}，说明优化没有改变主要物理设定和归一化方式。

\subsection{{未来工作}}

后续可以从数值参数和物理模型两方面继续推进。数值方面，可增加 photon packets 和径向 bins 数量，以降低统计噪声并更精细地刻画垂直结构。物理方面，可引入更真实的大气热结构、辐射吸收导致的局部加热反馈，以及随高度变化的吸收系数、散射系数和反照率；散射模型也可由简单各向同性散射扩展到更真实的非各向同性散射。

"""


def build_references():
    return r"""\section*{团队贡献}
{\small
四位同学均来自上海交通大学海洋学院。

\begin{enumerate}[leftmargin=2.2em,itemsep=0pt,topsep=0.2em]
\item 李思衡 523442910019：优化了 MCRT 模型，将温度和光学厚度逐步调整到接近真实大气的情况，并对结果进行了分析。
\item 胡逸平 523442910011：负责均匀球体 MCRT 模型的代码实现与解释，对 MCRT 与灰体模型的逃逸概率、辐射矩等结果，以及光学深度扫描结果进行对比分析。
\item 宋梦绮 523111910149：负责统一物理条件设定与方法论框架构建，系统梳理灰体大气模型与蒙特卡洛辐射传输方法的理论基础及对比研究思路。
\item 穆谢热普·艾力 523441910005：负责最终代码优化、并行化处理、cache miss 测量与性能分析，以及最终 LaTeX 报告整合与排版。
\end{enumerate}
}

\vspace{-0.8em}
{\small
\begin{thebibliography}{9}
\bibitem{chandrasekhar1960}
Chandrasekhar, S. (1960). \textit{Radiative Transfer}. Dover Publications.

\bibitem{rybicki1979}
Rybicki, G. B., \& Lightman, A. P. (1979). \textit{Radiative Processes in Astrophysics}. Wiley.

\bibitem{goody1989}
Goody, R. M., \& Yung, Y. L. (1989). \textit{Atmospheric Radiation: Theoretical Basis} (2nd ed.). Oxford University Press.

\bibitem{pierrehumbert2010}
Pierrehumbert, R. T. (2010). \textit{Principles of Planetary Climate}. Cambridge University Press.

\bibitem{lucy2005}
Lucy, L. B. (2005). Monte Carlo techniques for time-dependent radiative transfer in 3-D supernovae. \textit{Astronomy \& Astrophysics}, 429, 19--30. \url{https://doi.org/10.1051/0004-6361:20041656}

\bibitem{noebauer2019}
Noebauer, U. M., \& Sim, S. A. (2019). Monte Carlo radiative transfer. \textit{Living Reviews in Computational Astrophysics}, 5, 1. \url{https://doi.org/10.1007/s41115-019-0004-9}
\end{thebibliography}
}

\end{document}
"""


def main():
    copy_assets()
    original = load_json("mcrt_timing_results.json")
    optimized = load_json("mcrt_optimized_results.json")
    cache_rows = load_cache_rows()
    make_charts(original, optimized, cache_rows)

    tex = (
        build_preamble()
        + build_part1()
        + build_part2()
        + build_part3()
        + build_part4(original, optimized, cache_rows)
        + build_references()
    )
    output = REPORT / "final_report.tex"
    output.write_text(tex, encoding="utf-8")
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
