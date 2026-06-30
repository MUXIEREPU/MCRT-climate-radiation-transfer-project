# MCRT Climate Radiation Transfer Project

本仓库整理了气候学课程大作业中使用的蒙特卡洛辐射传输（MCRT）代码、优化版本、性能测量脚本、实验结果和最终 LaTeX 报告。项目主要比较灰体大气参考模型与 MCRT 模拟结果，并针对 Python 原始实现进行并行化与缓存友好优化。

## Repository structure

```text
.
├── src/
│   ├── original_mcrt.py                 # 原始 MCRT 实现，用作性能基线
│   └── optimized_parallel_mcrt.py       # 优化后的并行版本，主要运行入口
├── scripts/
│   ├── measure_cache_miss_xperf.ps1     # Windows xperf cache miss 测量脚本
│   └── build_final_report.py            # 根据数据和图表重新生成 LaTeX 报告
├── data/
│   ├── mcrt_timing_results.json         # 原始版本计时与模拟结果
│   ├── mcrt_optimized_results.json      # 优化版本计时与模拟结果
│   ├── mcrt_optimized_results_xperf.json
│   └── cache_profile_summary.csv        # xperf PMC profile weight 汇总
├── figures/
│   ├── non_isothermal_mcrt.png
│   ├── runtime_comparison.png
│   └── cache_profile.png
└── report/
    ├── final_report.tex
    ├── final_report.pdf
    └── assets/
```

## Environment

Recommended:

- Python 3.9+
- NumPy
- Matplotlib
- Windows PowerShell, if measuring cache counters with xperf
- TeX Live / MiKTeX with XeLaTeX, if compiling the report

Install Python dependencies:

```bash
pip install -r requirements.txt
```

## Quick start

Run a small optimized simulation:

```bash
python src/optimized_parallel_mcrt.py --packets 10000 --workers 4 --chunks 16 --json data/test_optimized.json
```

Run the full optimized experiment used in the report:

```bash
python src/optimized_parallel_mcrt.py --packets 1000000 --workers 16 --chunks 64 --json data/mcrt_optimized_results.json
```

Run the original baseline:

```bash
python src/original_mcrt.py
```

The original baseline is intentionally kept close to the course implementation. It uses fixed parameters in the script and is much slower than the optimized version.

## Optimized script parameters

Main entry:

```bash
python src/optimized_parallel_mcrt.py [options]
```

| Parameter | Default | Meaning |
|---|---:|---|
| `--packets` | `1000000` | Number of photon packets. Larger values reduce Monte Carlo noise but increase runtime. |
| `--nbins` | `50` | Number of radial bins used for path-length estimators of `J`, `H`, and `K`. |
| `--model` | `4` | Physics model selector. See model table below. |
| `--workers` | `0` | Number of worker processes. `0` means auto-detect using `os.cpu_count()`. |
| `--chunks` | `0` | Number of packet chunks. `0` means `4 * workers`. More chunks improve load balance but add scheduling overhead. |
| `--seed` | `42` | Random seed for reproducibility. |
| `--albedo` | `0.0` | Single-scattering albedo. `0.0` is pure absorption; nonzero values enable scattering path handling. |
| `--json` | `mcrt_optimized_results.json` | Output JSON path. |

Physics models:

| Model | Description |
|---:|---|
| `1` | Uniform reference model. |
| `2` | Simple non-isothermal model: temperature decreases linearly and density decreases exponentially. |
| `3` | ISA standard atmosphere model with realistic layered temperature and density. |
| `4` | ISA high-optical-depth model. This is model 3 with optical-depth scaling factor `5.0`; it is the default model used for optimization comparison. |

Fixed physical constants in `SimulationConfig`:

| Field | Default | Meaning |
|---|---:|---|
| `radius` | `1.0` | Normalized sphere radius. |
| `chi0` | `1.0` | Base extinction coefficient. |
| `source0` | `1.0` | Base source-function normalization. |
| `max_scatter` | `1000` | Safety limit for scattering events per photon packet. |

## Original baseline parameters

`src/original_mcrt.py` does not expose command-line arguments. The main experiment parameters are set inside `test_non_isothermal_mcrt()`:

| Parameter | Value |
|---|---:|
| `PHYSICS_MODEL` | `4` |
| `R` | `1.0` |
| `chi0` | `1.0` |
| `albedo` | `0.0` |
| `seed` | `42` |
| `N_packets` | `1000000` |
| `Nbins` | `50` |
| `sub_steps` | `10` |

Outputs:

- `mcrt_timing_results.json`
- `non_isothermal_mcrt.png`

## Optimization summary

The optimized implementation changes the scoring and execution strategy:

- Splits photon packets into chunks and processes them with `ProcessPoolExecutor`.
- Uses worker-local accumulators to avoid shared writes.
- Replaces the innermost `sub_steps` loop with exact line-sphere shell intersections.
- Uses NumPy vectorized operations for pure-absorption packet propagation.
- Improves spatial locality by accumulating into contiguous arrays.

Measured result in the saved experiment files:

| Version | Core simulation time | Total runtime | Photon packets |
|---|---:|---:|---:|
| Original | `247.55 s` | `248.53 s` | `1,000,000` |
| Optimized | `0.738 s` | `0.740 s` | `1,000,000` |

The core simulation speedup is about `335.6x` for the recorded run.

## Cache miss measurement

Cache-related measurements were collected with Windows Performance Toolkit `xperf`.

Requirements:

- Windows
- Windows Performance Toolkit installed
- Administrator PowerShell
- Hardware counters available on the CPU

Run from the repository root:

```powershell
.\scripts\measure_cache_miss_xperf.ps1
```

The script profiles three counters:

| Counter | Meaning |
|---|---|
| `CacheMisses` | Total cache misses sampled by xperf. |
| `LLCMisses` | Last-level cache misses. |
| `LLCReference` | Last-level cache references. |

The exported `data/cache_profile_summary.csv` contains xperf PMC profile weights. These are sampling weights, not exact event counts, but they are useful for relative comparison under the same measurement setup.

Recorded reductions:

| Counter | Original weight | Optimized weight | Reduction |
|---|---:|---:|---:|
| `CacheMisses` | `300,903,349` | `10,769,271` | `27.94x` |
| `LLCMisses` | `250,776,484` | `10,688,319` | `23.46x` |
| `LLCReference` | `233,757,895` | `10,710,690` | `21.82x` |

## Report

The final report is available at:

```text
report/final_report.pdf
```

Compile the LaTeX source:

```bash
cd report
xelatex final_report.tex
xelatex final_report.tex
```

Regenerate the report from saved data and figures:

```bash
python scripts/build_final_report.py
```

The generator reads `data/*.json` and `data/cache_profile_summary.csv`, updates performance figures, and writes `report/final_report.tex`.

## Suggested GitHub upload commands

```bash
cd github_release_mcrt
git init
git add .
git commit -m "Add MCRT climate radiation transfer project"
git branch -M main
git remote add origin <your-github-repo-url>
git push -u origin main
```

## Notes

- The original implementation is preserved for reproducibility and performance comparison.
- The optimized version is the recommended entry point for new experiments.
- Absolute runtimes vary with CPU model, worker count, background load, and whether xperf profiling is enabled.
- The course report references the saved experiment data in `data/` and the figures in `report/assets/`.
