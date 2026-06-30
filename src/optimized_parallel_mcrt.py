import argparse
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime

import numpy as np


ISA_LAYERS = np.array(
    [
        (0.0, 11.0, 288.15, -6.5),
        (11.0, 20.0, 216.65, 0.0),
        (20.0, 32.0, 216.65, 1.0),
        (32.0, 47.0, 228.65, 2.8),
        (47.0, 51.0, 270.65, 0.0),
        (51.0, 71.0, 270.65, -2.8),
        (71.0, 84.85, 214.65, -2.0),
    ],
    dtype=np.float64,
)

G = 9.80665
R_SPECIFIC = 287.05
R_KM = 84.85
EPS = 1.0e-12


@dataclass(frozen=True)
class SimulationConfig:
    n_packets: int = 1_000_000
    nbins: int = 50
    physics_model: int = 4
    radius: float = 1.0
    albedo: float = 0.0
    source0: float = 1.0
    chi0: float = 1.0
    seed: int = 42
    workers: int = 0
    chunks: int = 0
    max_scatter: int = 1000


def model_scaling(physics_model):
    return 5.0 if physics_model == 4 else 1.0


def prepare_isa_base_pressures(isa_layers=ISA_LAYERS):
    base_pressure = np.empty(isa_layers.shape[0], dtype=np.float64)
    base_pressure[0] = 101325.0

    for i in range(isa_layers.shape[0] - 1):
        z_b, z_t, t_b, lapse = isa_layers[i]
        dz = z_t - z_b
        pressure = base_pressure[i]
        if lapse == 0.0:
            base_pressure[i + 1] = pressure * np.exp(
                -G * dz * 1000.0 / (R_SPECIFIC * t_b)
            )
        else:
            exp_term = G / (R_SPECIFIC * lapse * 1000.0)
            base_pressure[i + 1] = pressure * (t_b / (t_b + lapse * dz)) ** exp_term

    return base_pressure


ISA_BASE_PRESSURE = prepare_isa_base_pressures()


def isa_layer_indices(z_km):
    tops = ISA_LAYERS[:, 1]
    idx = np.searchsorted(tops, z_km, side="right")
    return np.clip(idx, 0, ISA_LAYERS.shape[0] - 1)


def temperature_profile(r, physics_model):
    r = np.asarray(r, dtype=np.float64)
    if physics_model == 1:
        return np.ones_like(r)
    if physics_model == 2:
        return 1.0 - 0.7 * r

    z_km = r * R_KM
    idx = isa_layer_indices(z_km)
    z_b = ISA_LAYERS[idx, 0]
    t_b = ISA_LAYERS[idx, 2]
    lapse = ISA_LAYERS[idx, 3]
    return t_b + lapse * (z_km - z_b)


def isa_density_profile(z_km):
    z_km = np.asarray(z_km, dtype=np.float64)
    idx = isa_layer_indices(z_km)
    z_b = ISA_LAYERS[idx, 0]
    t_b = ISA_LAYERS[idx, 2]
    lapse = ISA_LAYERS[idx, 3]
    dz = z_km - z_b
    pressure = ISA_BASE_PRESSURE[idx].copy()
    temp = t_b + lapse * dz

    isothermal = lapse == 0.0
    pressure[isothermal] *= np.exp(
        -G * dz[isothermal] * 1000.0 / (R_SPECIFIC * t_b[isothermal])
    )

    variable = ~isothermal
    exp_term = G / (R_SPECIFIC * lapse[variable] * 1000.0)
    pressure[variable] *= (t_b[variable] / temp[variable]) ** exp_term

    return pressure / (R_SPECIFIC * temp)


def chi_profile(r, physics_model, chi0, scaling, rho0):
    r = np.asarray(r, dtype=np.float64)
    if physics_model == 1:
        return np.full_like(r, chi0)
    if physics_model == 2:
        return chi0 * np.exp(-r / 0.3)
    return (isa_density_profile(r * R_KM) / rho0) * chi0 * scaling


def source_profile(r, physics_model, source0, radius, t_surface):
    r = np.asarray(r, dtype=np.float64)
    if physics_model == 1:
        return source0 * (r / radius) ** 2
    if physics_model == 2:
        return source0 * ((1.0 - 0.7 * r) / 0.3) ** 4
    return source0 * (temperature_profile(r, physics_model) / t_surface) ** 4


def random_unit_vectors(rng, n):
    z = 2.0 * rng.random(n) - 1.0
    phi = 2.0 * np.pi * rng.random(n)
    xy = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    out = np.empty((n, 3), dtype=np.float64)
    out[:, 0] = xy * np.cos(phi)
    out[:, 1] = xy * np.sin(phi)
    out[:, 2] = z
    return out


def dist_to_boundary_batch(pos, direction, radius):
    r2 = np.einsum("ij,ij->i", pos, pos, optimize=True)
    r = np.sqrt(r2)
    dot = np.einsum("ij,ij->i", pos, direction, optimize=True)
    mu = np.divide(dot, r, out=np.zeros_like(dot), where=r > EPS)
    under_root = radius * radius - r2 * (1.0 - mu * mu)
    return -r * mu + np.sqrt(np.maximum(0.0, under_root))


def ball_interval_integrals(q, impact2, seg_len, edge_radius, weight):
    edge2 = edge_radius * edge_radius
    active = impact2 < edge2
    ds_sum = 0.0
    mu_sum = 0.0
    mu2_sum = 0.0

    if not np.any(active):
        return ds_sum, mu_sum, mu2_sum

    q_a = q[active]
    impact2_a = impact2[active]
    seg_len_a = seg_len[active]
    weight_a = weight[active]

    root = np.sqrt(np.maximum(0.0, edge2 - impact2_a))
    s0 = np.maximum(0.0, -q_a - root)
    s1 = np.minimum(seg_len_a, -q_a + root)
    valid = s1 > s0

    if not np.any(valid):
        return ds_sum, mu_sum, mu2_sum

    s0 = s0[valid]
    s1 = s1[valid]
    q_a = q_a[valid]
    impact2_a = impact2_a[valid]
    weight_a = weight_a[valid]

    x0 = q_a + s0
    x1 = q_a + s1
    ds = s1 - s0
    r0 = np.sqrt(x0 * x0 + impact2_a)
    r1 = np.sqrt(x1 * x1 + impact2_a)
    mu_int = r1 - r0

    impact = np.sqrt(np.maximum(0.0, impact2_a))
    mu2_int = ds.copy()
    non_radial = impact > EPS
    mu2_int[non_radial] = (x1[non_radial] - x0[non_radial]) - impact[
        non_radial
    ] * (
        np.arctan2(x1[non_radial], impact[non_radial])
        - np.arctan2(x0[non_radial], impact[non_radial])
    )

    ds_sum = float(np.sum(weight_a * ds))
    mu_sum = float(np.sum(weight_a * mu_int))
    mu2_sum = float(np.sum(weight_a * mu2_int))
    return ds_sum, mu_sum, mu2_sum


def score_segments_by_shell(pos, direction, seg_len, weight, radius, nbins):
    q = np.einsum("ij,ij->i", pos, direction, optimize=True)
    p2 = np.einsum("ij,ij->i", pos, pos, optimize=True)
    impact2 = np.maximum(0.0, p2 - q * q)
    edges = np.linspace(0.0, radius, nbins + 1)

    ball_l = np.zeros(nbins + 1, dtype=np.float64)
    ball_mu = np.zeros(nbins + 1, dtype=np.float64)
    ball_mu2 = np.zeros(nbins + 1, dtype=np.float64)

    for edge_idx in range(1, nbins + 1):
        (
            ball_l[edge_idx],
            ball_mu[edge_idx],
            ball_mu2[edge_idx],
        ) = ball_interval_integrals(q, impact2, seg_len, edges[edge_idx], weight)

    return np.diff(ball_l), np.diff(ball_mu), np.diff(ball_mu2)


def run_absorption_chunk(args):
    chunk_idx, start, stop, config_dict, scaling, rho0, t_surface = args
    cfg = SimulationConfig(**config_dict)
    n = stop - start
    rng = np.random.default_rng(cfg.seed + 1_000_003 * (chunk_idx + 1))

    radius_samples = cfg.radius * rng.random(n) ** (1.0 / 3.0)
    pos = radius_samples[:, None] * random_unit_vectors(rng, n)
    direction = random_unit_vectors(rng, n)
    s_bound = dist_to_boundary_batch(pos, direction, cfg.radius)

    midpoint = pos + 0.5 * s_bound[:, None] * direction
    r_mid = np.linalg.norm(midpoint, axis=1)
    chi_mid = chi_profile(r_mid, cfg.physics_model, cfg.chi0, scaling, rho0)
    tau_interact = -np.log1p(-rng.random(n))
    tau_bound = chi_mid * s_bound
    escaped = tau_interact > tau_bound
    seg_len = np.where(escaped, s_bound, tau_interact / chi_mid)
    weight = source_profile(
        radius_samples, cfg.physics_model, cfg.source0, cfg.radius, t_surface
    )

    path_l, path_mu, path_mu2 = score_segments_by_shell(
        pos, direction, seg_len, weight, cfg.radius, cfg.nbins
    )
    return chunk_idx, path_l, path_mu, path_mu2, int(np.count_nonzero(escaped))


def score_one_segment_exact(pos, direction, seg_len, weight, radius, nbins, accum):
    if seg_len <= EPS:
        return

    q = float(np.dot(pos, direction))
    p2 = float(np.dot(pos, pos))
    impact2 = max(0.0, p2 - q * q)
    points = [0.0, seg_len]
    dr = radius / nbins

    for edge_idx in range(1, nbins):
        edge = edge_idx * dr
        edge2 = edge * edge
        if edge2 > impact2:
            root = math.sqrt(max(0.0, edge2 - impact2))
            for value in (-q - root, -q + root):
                if EPS < value < seg_len - EPS:
                    points.append(value)

    points = sorted(set(round(value, 12) for value in points))

    for s0, s1 in zip(points[:-1], points[1:]):
        ds = s1 - s0
        if ds <= EPS:
            continue
        smid = 0.5 * (s0 + s1)
        xmid = q + smid
        rmid = math.sqrt(xmid * xmid + impact2)
        bin_idx = min(nbins - 1, max(0, int(rmid / dr)))

        x0 = q + s0
        x1 = q + s1
        r0 = math.sqrt(x0 * x0 + impact2)
        r1 = math.sqrt(x1 * x1 + impact2)
        mu_int = r1 - r0

        if impact2 <= EPS:
            mu2_int = ds
        else:
            impact = math.sqrt(impact2)
            mu2_int = (x1 - x0) - impact * (
                math.atan2(x1, impact) - math.atan2(x0, impact)
            )

        accum[0][bin_idx] += weight * ds
        accum[1][bin_idx] += weight * mu_int
        accum[2][bin_idx] += weight * mu2_int


def run_scattering_chunk(args):
    chunk_idx, start, stop, config_dict, scaling, rho0, t_surface = args
    cfg = SimulationConfig(**config_dict)
    rng = np.random.default_rng(cfg.seed + 1_000_003 * (chunk_idx + 1))
    path_l = np.zeros(cfg.nbins, dtype=np.float64)
    path_mu = np.zeros(cfg.nbins, dtype=np.float64)
    path_mu2 = np.zeros(cfg.nbins, dtype=np.float64)
    escaped_count = 0

    for _ in range(start, stop):
        packet_r = cfg.radius * rng.random() ** (1.0 / 3.0)
        pos = packet_r * random_unit_vectors(rng, 1)[0]
        direction = random_unit_vectors(rng, 1)[0]
        weight = float(
            source_profile(
                np.array([packet_r]),
                cfg.physics_model,
                cfg.source0,
                cfg.radius,
                t_surface,
            )[0]
        )

        n_scatter = 0
        while n_scatter < cfg.max_scatter:
            s_bound = float(dist_to_boundary_batch(pos[None, :], direction[None, :], cfg.radius)[0])
            midpoint = pos + 0.5 * s_bound * direction
            r_mid = float(np.linalg.norm(midpoint))
            chi_mid = float(
                chi_profile(
                    np.array([r_mid]), cfg.physics_model, cfg.chi0, scaling, rho0
                )[0]
            )
            tau_interact = -math.log1p(-rng.random())
            tau_bound = chi_mid * s_bound

            if tau_interact > tau_bound:
                score_one_segment_exact(
                    pos,
                    direction,
                    s_bound,
                    weight,
                    cfg.radius,
                    cfg.nbins,
                    (path_l, path_mu, path_mu2),
                )
                escaped_count += 1
                break

            s_interact = tau_interact / chi_mid
            score_one_segment_exact(
                pos,
                direction,
                s_interact,
                weight,
                cfg.radius,
                cfg.nbins,
                (path_l, path_mu, path_mu2),
            )

            if rng.random() < cfg.albedo:
                pos = pos + s_interact * direction
                direction = random_unit_vectors(rng, 1)[0]
                n_scatter += 1
            else:
                break

    return chunk_idx, path_l, path_mu, path_mu2, escaped_count


def make_chunks(n_packets, chunks):
    chunk_size = (n_packets + chunks - 1) // chunks
    out = []
    for chunk_idx in range(chunks):
        start = chunk_idx * chunk_size
        stop = min(n_packets, start + chunk_size)
        if start < stop:
            out.append((chunk_idx, start, stop))
    return out, chunk_size


def run_optimized_mcrt(config):
    workers = config.workers or (os.cpu_count() or 1)
    workers = max(1, min(workers, config.n_packets))
    chunks = config.chunks or max(workers * 4, 1)
    chunks = max(1, min(chunks, config.n_packets))
    chunk_specs, chunk_size = make_chunks(config.n_packets, chunks)

    scaling = model_scaling(config.physics_model)
    rho0 = float(isa_density_profile(np.array([0.0]))[0])
    t_surface = float(temperature_profile(np.array([1.0]), config.physics_model)[0])
    config_dict = asdict(config)
    worker_func = run_absorption_chunk if config.albedo == 0.0 else run_scattering_chunk

    path_l = np.zeros(config.nbins, dtype=np.float64)
    path_mu = np.zeros(config.nbins, dtype=np.float64)
    path_mu2 = np.zeros(config.nbins, dtype=np.float64)
    n_escaped = 0

    worker_args = [
        (chunk_idx, start, stop, config_dict, scaling, rho0, t_surface)
        for chunk_idx, start, stop in chunk_specs
    ]

    t_start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(worker_func, item) for item in worker_args]
        completed = 0
        for future in as_completed(futures):
            _, chunk_l, chunk_mu, chunk_mu2, chunk_escaped = future.result()
            path_l += chunk_l
            path_mu += chunk_mu
            path_mu2 += chunk_mu2
            n_escaped += chunk_escaped
            completed += 1
            print(f"  optimized progress: {completed}/{len(futures)} chunks...", flush=True)

    elapsed = time.perf_counter() - t_start

    r_edges = np.linspace(0.0, config.radius, config.nbins + 1)
    r_centers = 0.5 * (r_edges[:-1] + r_edges[1:])
    v_bins = (4.0 * np.pi / 3.0) * (r_edges[1:] ** 3 - r_edges[:-1] ** 3)
    r_integ = np.linspace(0.0, config.radius, 1000)
    l_total = 4.0 * np.pi * np.trapezoid(
        source_profile(
            r_integ,
            config.physics_model,
            config.source0,
            config.radius,
            t_surface,
        )
        * r_integ**2,
        r_integ,
    )
    chi_abs_bins = (
        chi_profile(r_centers, config.physics_model, config.chi0, scaling, rho0)
        * (1.0 - config.albedo)
    )
    norm_factor = (np.mean(chi_abs_bins) * l_total) / (
        4.0 * np.pi * config.n_packets
    )

    return {
        "P_esc_MC": n_escaped / config.n_packets if config.n_packets else 0.0,
        "J_profile": norm_factor * path_l / v_bins,
        "H_profile": norm_factor * path_mu / v_bins,
        "K_profile": norm_factor * path_mu2 / v_bins,
        "r_centers": r_centers,
        "elapsed_time": elapsed,
        "N_escaped": n_escaped,
        "N_packets": config.n_packets,
        "Nbins": config.nbins,
        "albedo": config.albedo,
        "L_total": l_total,
        "R": config.radius,
        "chi": config.chi0,
        "PHYSICS_MODEL": config.physics_model,
        "scaling": scaling,
        "tau_eff_display": scaling,
        "parallel_workers": workers,
        "chunks": len(chunk_specs),
        "chunk_size": chunk_size,
        "scoring": "vectorized_exact_shell_integrals"
        if config.albedo == 0.0
        else "exact_shell_integrals_with_scattering",
        "seed": config.seed,
        "cache_notes": [
            "worker-local contiguous accumulators avoid shared writes",
            "chunked structure-of-arrays operations improve spatial locality",
            "shell integrals remove the original sub_steps loop",
        ],
    }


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


def save_results_to_json(results, save_path):
    payload = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "simulation_elapsed_seconds": results.get("elapsed_time"),
        "total_elapsed_seconds": results.get("total_elapsed_time"),
        "results": to_json_serializable(results),
    }
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Optimized parallel MCRT without plotting output."
    )
    parser.add_argument("--packets", type=int, default=1_000_000)
    parser.add_argument("--nbins", type=int, default=50)
    parser.add_argument("--model", type=int, choices=(1, 2, 3, 4), default=4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--chunks", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--albedo", type=float, default=0.0)
    parser.add_argument("--json", default="mcrt_optimized_results.json")
    return parser.parse_args()


def main():
    args = parse_args()
    config = SimulationConfig(
        n_packets=args.packets,
        nbins=args.nbins,
        physics_model=args.model,
        albedo=args.albedo,
        seed=args.seed,
        workers=args.workers,
        chunks=args.chunks,
    )

    total_start = time.perf_counter()
    results = run_optimized_mcrt(config)
    results["total_elapsed_time"] = time.perf_counter() - total_start
    save_results_to_json(results, args.json)

    print("\n=== Optimized parallel MCRT results ===")
    print(f"Packets: {results['N_packets']:,}")
    print(f"Workers: {results['parallel_workers']}")
    print(f"Chunks: {results['chunks']}")
    print(f"Escaped: {results['N_escaped']}")
    print(f"P_esc: {results['P_esc_MC']:.6f}")
    print(f"L_total: {results['L_total']:.4f}")
    print(f"Core simulation: {results['elapsed_time']:.2f}s")
    print(f"Total runtime: {results['total_elapsed_time']:.2f}s")
    print(f"JSON saved to: {args.json}")


if __name__ == "__main__":
    main()
