"""Stage 2.1: generate and audit raw IEEE118 wind, solar, load curves."""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
STAGE1 = ROOT.parent / "02 约束反向推理_灵敏度分析" / "02_ieee118_sensitivity_v2"
MODEL = STAGE1 / "env118_supply_guarantee_v2.py"
THRESHOLDS = STAGE1 / "result118_v2" / "thresholds_118_v2.json"
COUNTS = {"normal": 900, "boundary": 120, "extreme_capacity": 60,
          "extreme_ramp": 60, "extreme_duration": 60}
SMOKE_COUNTS = dict(zip(COUNTS, (10, 5, 4, 3, 3)))
CHANNELS = ("wind", "solar", "load")
FEATURES = ("peak_load", "peak_net_load", "max_net_load_up_ramp", "max_net_load_down_ramp",
            "peak_valley_net_load", "evening_re_mean", "low_re_hours", "daily_load_energy")
HOURS = np.arange(24)
SEED = 2026
LOWER = np.array([0, 0, 1500])[:, None]
UPPER = np.array([2400, 1600, 7500])[:, None]


@lru_cache(maxsize=1)
def load_source():
    config = json.loads(THRESHOLDS.read_text(encoding="utf-8"))
    model_hash = hashlib.sha256(MODEL.read_bytes()).hexdigest()
    if not config["ready_for_stage2"] or config["model_sha256"] != model_hash:
        raise ValueError("Stage 1 threshold configuration does not match its audited model")
    spec = importlib.util.spec_from_file_location("stage1_ieee118_v2", MODEL)
    model = importlib.util.module_from_spec(spec)
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(model)
        env = model.environment()
    finally:
        sys.dont_write_bytecode = previous
    baseline = np.stack([env["baseline_wind"], env["baseline_solar"],
                         env["baseline_load"] * config["baseline_config"]["alpha_base"]])
    if not np.isclose(baseline[2].max(), config["baseline_config"]["load_peak"]):
        raise ValueError("Stage 1 baseline load does not match the configuration")
    if (env["wind_capacity"], env["solar_capacity"]) != (2400, 1600):
        raise ValueError("Stage 1 renewable capacities do not match the physical bounds")
    return model, config, baseline


def sampling_limits(config):
    network = sorted((r for r in config["capacity_thresholds"] if r["network"]),
                     key=lambda r: r["alpha_renewable"])
    support = [r["f1_support"]["net_load_peak_interval"][0] for r in network]
    shed = [r["eens"]["net_load_peak_interval"][1] for r in network]
    isolated = min(r["eens"]["net_load_peak_interval"][0]
                   for r in config["capacity_thresholds"] if not r["network"])
    pure = np.mean(config["pure_ramp_milp_thresholds"]["f1_support"]["max_up_ramp_interval"])
    ramp = next(r for r in config["ramp_thresholds"] if r["network"])
    ramp_grid = ramp["f1_support"]["max_up_ramp_interval"][0]
    duration = next(r for r in config["duration_thresholds"]
                    if r["mode"] == "lp" and np.isclose(r["alpha_load"], 1.15))
    window_start = duration["f1_support"]["hours_interval"][1]
    window_end = duration["eens"]["hours_interval"][1] + 2
    return dict(
        normal_peak=min(support),
        capacity_renewable=[r["alpha_renewable"] for r in network],
        capacity_support=support,
        boundary_peak=(max(5150, min(support)-125), min(5380, min(shed)+75)),
        capacity_peak=(max(5350, min(support)+75), min(6200, max(shed)+425, isolated)),
        ramp_delta=(max(2800, pure-640), min(4600, ramp_grid+540)),
        ramp_peak=ramp["peak_net_load"],
        ramp_grid=ramp_grid,
        duration_hours=(window_start, window_end),
        duration_load=duration["alpha_load"],
    )


def perturb(rng, baseline, scales, strength=(.07, .055, .025)):
    phi = rng.uniform(.75, .90, size=(3, 1))
    innovations = rng.normal(size=(3, 24))
    # Common weather innovation couples the wind and solar perturbations.
    innovations[1] = .35*innovations[0] + np.sqrt(1-.35**2)*innovations[1]
    noise = innovations[:, :1].copy() * np.ones((1, 24))
    for hour in range(1, 24):
        noise[:, hour] = (phi[:, 0]*noise[:, hour-1]
                          + np.sqrt(1-phi[:, 0]**2)*innovations[:, hour])
    return baseline * np.asarray(scales)[:, None] * (1+np.asarray(strength)[:, None]*noise)


def low_window(curve, baseline, rng, length, factor_range):
    center = int(rng.integers(17, 20))
    start = min(center-length//2, 24-length)
    end = start + length
    shoulder = int(rng.integers(1, 3))
    distance = np.maximum(np.maximum(start-HOURS, HOURS-(end-1)), 0)
    weight = .5 * (1 + np.cos(np.pi*np.minimum(distance/(shoulder+1), 1)))
    low = baseline[:2] * rng.uniform(*factor_range, size=(2, 1))
    curve[:2] = curve[:2]*(1-weight) + low*weight


def ramp_profile(curve, rng, limits):
    end = int(rng.integers(17, 19))
    before = end-1
    lo, hi = limits["ramp_delta"]
    rise = rng.triangular(lo, hi-100, hi)
    peak = limits["ramp_peak"] + rng.uniform(-160, 90)
    # Bright afternoon followed by a drop near sunset, with a late load recovery.
    curve[1] *= 1 + rng.uniform(.16, .30)*np.exp(-.5*((HOURS-14)/2.4)**2)
    curve[1, end:] *= rng.uniform(.08, .35)
    curve = np.clip(curve, LOWER, UPPER)
    renewable = curve[:2].sum(axis=0)
    evening = np.arange(end, 23)
    target = peak - rng.uniform(85, 155)*(evening-end)
    curve[2, evening] += .85*(target+renewable[evening]-curve[2, evening])
    curve[2, end] = peak + renewable[end]
    trough = peak-rise+renewable[before]
    # A multi-hour dip avoids generating the target through an isolated spike.
    afternoon = np.arange(13, end)
    weight = np.interp(afternoon, [13, before-2, before-1, before], [0, .45, .80, 1])
    curve[2, afternoon] += weight*(trough-curve[2, before])
    return curve, end


def physically_valid(curve, night):
    finite = np.isfinite(curve).all()
    bounds = ((curve >= LOWER) & (curve <= UPPER)).all()
    dark = (curve[1, night] == 0).all()
    # Disallow large single-hour jumps that immediately reverse on either side
    # of an isolated point. The sustained evening ramp is an allowed transition.
    steps = np.diff(curve.astype(float), axis=1)
    reversals = steps[:, :-1]*steps[:, 1:] < 0
    spike = reversals & (np.minimum(abs(steps[:, :-1]), abs(steps[:, 1:]))
                         > np.array([350, 450, 1200])[:, None])
    return bool(finite and bounds and dark and not spike.any())


def features(curve, baseline):
    wind, solar, load = curve.astype(np.float64)
    renewable = wind + solar
    net = load - renewable
    steps = np.diff(net)
    low = renewable < .25*baseline[:2].sum(axis=0)
    changes = np.diff(np.r_[False, low, False].astype(int))
    runs = np.flatnonzero(changes == -1) - np.flatnonzero(changes == 1)
    return (load.max(), net.max(), max(0, steps.max()), max(0, -steps.min()),
            np.ptp(net), renewable[17:22].mean(), runs.max(initial=0), load.sum())


def generate(seed, baseline, limits):
    rng = np.random.default_rng(seed)
    curves, groups, rows = [], [], []
    night = baseline[1] == 0
    for group, count in COUNTS.items():
        for day in range(count):
            season = np.sin(2*np.pi*rng.random())
            for _ in range(1000):
                if group == "normal":
                    scales = np.clip(
                        [1-.14*season+rng.normal(0,.065), .96+.18*season+rng.normal(0,.12),
                         .96-.085*season+rng.normal(0,.055)], [.65,.65,.82], [1.25,1.25,1.08])
                elif group == "boundary":
                    re = rng.uniform(.35,.85) if day % 2 == 0 else rng.uniform(.79,.85)
                    load_bounds = (1.08,1.18) if day % 2 == 0 else (1.15,1.18)
                    scales = [re, re, rng.uniform(*load_bounds)]
                elif group == "extreme_capacity":
                    re = rng.uniform(.05,.55)
                    scales = [re, re, rng.uniform(1.14,1.28)]
                elif group == "extreme_ramp":
                    scales = [rng.uniform(.95,1.40), rng.uniform(1.05,1.24), rng.uniform(.87,1.04)]
                else:
                    anchor = limits["duration_load"]
                    scales = [rng.uniform(.85,1.12), rng.uniform(.85,1.12),
                              rng.triangular(max(1.12,anchor-.03),anchor+.045,min(1.24,anchor+.09))]
                curve = perturb(rng, baseline, scales)
                if group == "boundary" and day % 2 == 0:
                    low_window(curve, baseline, rng,
                               int(rng.integers(limits["duration_hours"][0]-2,limits["duration_hours"][0]+1)),
                               (.16,.25))
                if group == "extreme_duration":
                    lo, hi = limits["duration_hours"]
                    low_window(curve, baseline, rng, int(rng.integers(lo,hi+1)), (.05,.20))
                if group == "extreme_ramp":
                    curve, ramp_end = ramp_profile(curve, rng, limits)
                curve = np.clip(curve, LOWER, UPPER).astype(np.float32)
                curve[1, night] = 0
                feat = features(curve, baseline)
                peak, rise = feat[1:3]
                if not physically_valid(curve, night) or rise > 5000 or feat[3] > 2500:
                    continue
                if group == "normal" and (peak >= limits["normal_peak"] or rise >= 2500):
                    continue
                if group == "boundary" and not limits["boundary_peak"][0] <= peak <= limits["boundary_peak"][1]:
                    continue
                if group == "boundary" and day % 2 == 1:
                    onset = np.interp(re, limits["capacity_renewable"], limits["capacity_support"])
                    if peak < max(onset, limits["boundary_peak"][1]-18):
                        continue
                if group == "extreme_capacity":
                    onset = np.interp(re, limits["capacity_renewable"], limits["capacity_support"])
                    if not max(onset,limits["capacity_peak"][0]) <= peak <= limits["capacity_peak"][1]:
                        continue
                if group == "extreme_ramp":
                    net = curve[2]-curve[:2].sum(axis=0)
                    if not limits["ramp_delta"][0] <= rise <= limits["ramp_delta"][1]:
                        continue
                    if np.argmax(np.diff(net))+1 != ramp_end:
                        continue
                if group == "extreme_duration" and not 4 <= feat[6] <= 10:
                    continue
                curves.append(curve)
                groups.append(group)
                rows.append(feat)
                break
            else:
                raise RuntimeError(f"Could not sample {group} day {day}")
    return np.stack(curves), np.asarray(groups), np.asarray(rows, dtype=np.float32)


def stratified_split(mechanisms, rng):
    split = np.empty(len(mechanisms), dtype="U5")
    for group, count in COUNTS.items():
        idx = rng.permutation(np.flatnonzero(mechanisms == group))
        train, validation = 8*count//10, 9*count//10
        split[idx[:train]], split[idx[train:validation]], split[idx[validation:]] = "train", "val", "test"
    return split


def smoke_case(item):
    index, curve = item
    model, _, _ = load_source()
    wind, solar, load = curve
    result = model.solve_118_supply_guarantee(load, wind, solar, mode="lp",
                                              objective_levels=3, time_limit=30)
    return index, {key: result.get(key) for key in ("status", "feasible", "risk_optimal",
            "f1_support", "eens", "curtailment", "max_line_loading_ratio", "constraint_violation")}


def run_smoke(curves, mechanisms, split, rng):
    indices = np.concatenate([rng.choice(np.flatnonzero((mechanisms == group) & (split == "train")),
                                          count, replace=False)
                              for group, count in SMOKE_COUNTS.items()])
    # Limit native threads per worker to keep parallel LPs from oversubscribing the CPU.
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=min(6, os.cpu_count() or 1)) as pool:
        result = list(pool.map(smoke_case, ((int(i), curves[i]) for i in indices)))
    return result, time.perf_counter()-start


def plot_results(out, curves, kinds, stats, config):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ("#326389", "#956017", "#8d3d49", "#71548b", "#197a67")
    titles = ("Normal", "Boundary", "Extreme capacity", "Extreme ramp", "Extreme duration")
    fig, axes = plt.subplots(5, 3, figsize=(11, 11), sharex=True, layout="constrained")
    for row, (group, title, color) in enumerate(zip(COUNTS, titles, colors)):
        group_curves = curves[kinds == group]
        qs = np.quantile(group_curves, [.10,.50,.90], axis=0)
        group_stats = stats[kinds == group]
        metric = {"extreme_ramp": 2, "extreme_duration": 6}.get(group, 1)
        example = np.argsort(group_stats[:, metric], kind="stable")[len(group_curves)//2]
        for col, channel in enumerate(CHANNELS):
            ax = axes[row,col]
            ax.fill_between(HOURS, qs[0,col], qs[2,col], color=color, alpha=.22, label="10th–90th percentile")
            ax.plot(HOURS, qs[1,col], color=color, ls="--", lw=1.15, label="Median by hour")
            ax.plot(HOURS, group_curves[example,col], color=color, lw=1.45, label="Example day")
            ax.set_ylim((0, 1550) if col == 0 else (0,1680) if col == 1 else (1000,7200))
            ax.grid(alpha=.15)
            if row == 0:
                ax.set_title(channel.capitalize())
            if col == 0:
                ax.set_ylabel(f"{title} (MW)")
            if row == 4:
                ax.set_xlabel("Hour")
            ax.set_xticks([0,6,12,18,23])
    axes[0,2].legend(loc="lower right", fontsize=7, frameon=False)
    fig.suptitle("IEEE 118 synthetic daily profiles")
    fig.savefig(out/"fig_synth_profiles.png", dpi=300)
    plt.close(fig)

    fig, (ax, ax_peak, ax_ramp) = plt.subplots(1, 3, figsize=(14, 4.8), layout="constrained",
                                              gridspec_kw={"width_ratios": [1.5,1,1]})
    for group, title, color in zip(COUNTS, titles, colors):
        subset = stats[kinds == group]
        ax.scatter(subset[:,1], subset[:,2], s=10, alpha=.47, linewidths=0, color=color, label=title)
        ax_peak.hist(subset[:,1], bins=np.arange(1800,7001,100), weights=np.full(len(subset),1/len(subset)),
                     histtype="step", lw=1.5, color=color)
        ax_ramp.hist(subset[:,2], bins=np.arange(0,5001,125), weights=np.full(len(subset),1/len(subset)),
                     histtype="step", lw=1.5, color=color)
    cap = next(r for r in config["capacity_thresholds"] if r["network"] and r["alpha_renewable"] == 1)
    net = next(r for r in config["ramp_thresholds"] if r["network"])
    cap_value = cap["f1_support"]["net_load_peak_interval"][0]
    for a in (ax, ax_peak):
        a.axvline(cap_value, color="#303030", ls="--", lw=1, label="1A network support, RES ×1")
    for name, val, color in [
        ("1B pure ramp, MILP", np.mean(config["pure_ramp_milp_thresholds"]["f1_support"]["max_up_ramp_interval"]), "#333333"),
        ("1B network ramp, LP", net["f1_support"]["max_up_ramp_interval"][0], "#757575"),
    ]:
        ax.axhline(val, color=color, ls="--", lw=1)
        ax_ramp.axvline(val, color=color, ls="--", lw=1, label=name)
    ax.set(xlabel="Peak net load (MW)", ylabel="Maximum upward net-load ramp (MW/h)")
    ax_peak.set(xlabel="Peak net load (MW)", ylabel="Share within each class")
    ax_ramp.set(xlabel="Maximum upward net-load ramp (MW/h)", ylabel="Share within each class")
    for a in (ax, ax_peak, ax_ramp):
        a.legend(fontsize=7, frameon=False, loc="upper left")
        a.grid(alpha=.15)
    fig.savefig(out/"fig_synth_features_vs_thresholds.png", dpi=300)
    plt.close(fig)


def write_outputs(out, curves, mechanisms, stats, split, smoke, seconds, baseline, config, limits):
    ids = np.asarray([f"ieee118_{n+1:04d}" for n in range(len(curves))])
    regimes = np.where(np.char.startswith(mechanisms, "extreme_"), "extreme", mechanisms)
    np.savez_compressed(out/"dataset_118_raw.npz", curves=curves, channel_names=CHANNELS,
        day_ids=ids, regime_group=regimes, mechanism_type=mechanisms, split=split,
        feature_names=FEATURES, features=stats, seed=SEED, source_thresholds_file=str(THRESHOLDS))
    with (out/"dataset_118_metadata.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(("day_id", "regime_group", "mechanism_type", "split", *FEATURES))
        for i, row in enumerate(stats):
            writer.writerow((ids[i], regimes[i], mechanisms[i], split[i], *[float(v) for v in row]))
    report = [
        "# IEEE118 阶段 2.1 数据合成质检", "",
        f"随机种子 {SEED}。原始曲线尺寸 {curves.shape}，通道顺序 wind、solar、load，单位 MW。"
        "按小时积分得到 MWh。保存的曲线与特征均为 float32。Scaler 由阶段 2.3 在训练集上拟合。",
        f"阈值来源 `{THRESHOLDS}`", "",
        f"阈值 SHA256 `{hashlib.sha256(THRESHOLDS.read_bytes()).hexdigest()}`",
        f"环境源码 SHA256 `{config['model_sha256']}`", "",
        "## 分组和划分", "",
        "| 机制 | 总数 | 训练 | 验证 | 测试 |", "|---|---:|---:|---:|---:|",
    ]
    for group, count in COUNTS.items():
        subsets = [int(((mechanisms == group) & (split == s)).sum()) for s in ("train","val","test")]
        report.append(f"| {group} | {count} | {subsets[0]} | {subsets[1]} | {subsets[2]} |")
    report.extend([
        "| 合计 | 1200 | 960 | 120 | 120 |", "",
        "## 采样依据与物理质检", "",
        "所有曲线保留日内基准形态和 AR(1) 扰动，其中常态日还加入季节尺度变化。"
        "持续窗口使用随机中心、风光联合压低和余弦过渡。"
        "爬坡组在 16→17 或 17→18 小时产生主要上升，午后负荷回落覆盖多小时。",
        f"常态净负荷峰值上限 {limits['normal_peak']:.2f} MW，小时上升低于 2500 MW/h。",
        f"临界峰值带 {limits['boundary_peak'][0]:.2f}–{limits['boundary_peak'][1]:.2f} MW。"
        "临界组一半叠加由 1C 支援边界锚定的短低风光窗口，另一半贴近 1A 过渡带上侧。",
        f"容量峰值带 {limits['capacity_peak'][0]:.2f}–{limits['capacity_peak'][1]:.2f} MW。"
        "按风光倍率线性插值 1A 有网支援边界并筛选容量样本。",
        f"晚峰上升带 {limits['ramp_delta'][0]:.2f}–{limits['ramp_delta'][1]:.2f} MW/h。"
        "在范围内偏重较陡坡度，以覆盖 LP 的触发侧。",
        "1B 阈值来自阶段一指定阶跃路径，图中用于定位采样范围。"
        "机理类型描述采样扰动，实际支援与切负荷以优化器求解为准。",
        "风电 0–2400 MW，光伏 0–1600 MW，全部夜间光伏为 0，负荷 1500–7500 MW。"
        "全部样本有限且无相邻双向大跳变尖刺。全样本净负荷小时上升不超过 5000 MW/h，下降不超过 2500 MW/h。",
        "分量尖刺定义为同一小时前后的跳变方向相反且两侧均超过阈值，风、光、荷分别为 350、450、1200 MW。",
        f"物理护栏通过 1200/1200。夜间按基准光伏为零的 {int((baseline[1]==0).sum())} 个时点定义。",
        "晚间风光均值包含 17、18、19、20、21 时五个时点，下降爬坡保存为正值幅度。",
        "低风光持续时长按逐小时风光总出力严格低于当小时基准总出力的 25% 计算。",
        "", "## 各组特征统计", "",
        "| 机制 | 特征 | 均值 | P05 | P50 | P95 |", "|---|---|---:|---:|---:|---:|",
    ])
    for group in COUNTS:
        subset = stats[mechanisms == group]
        quantiles = np.quantile(subset, [.05,.50,.95], axis=0)
        for i, feature in enumerate(FEATURES):
            report.append(f"| {group} | {feature} | {subset[:,i].mean():.2f} | "
                          + " | ".join(f"{v:.2f}" for v in quantiles[:,i]) + " |")
    report.extend(["", "## 25 条 LP 冒烟质检", "",
        f"固定种子分层随机抽取训练集，使用原线路额定值，含紧致爬坡，耗时 {seconds:.1f} 秒。"
        "支援或 ENS 超过 0.001 MWh 即触发。异常崩溃以 ENS 超过当日负荷电量的 5% 为筛查口径。",
        "", "| 机制 | 可行且已证最优 | 触发数 | 最大支援 MWh | 最大 ENS MWh |",
        "|---|---:|---:|---:|---:|"])
    triggered = lambda r: r["f1_support"] > .001 or r["eens"] > .001
    for group in COUNTS:
        selected = [r for i,r in smoke if mechanisms[i] == group]
        report.append(f"| {group} | {len(selected)}/{SMOKE_COUNTS[group]} | {sum(map(triggered, selected))} | "
                      f"{max(r['f1_support'] for r in selected):.4f} | {max(r['eens'] for r in selected):.4f} |")
    report.extend(["", "| 样本 | 机制 | LP 状态 | 支援 MWh | ENS MWh | 弃电 MWh | 最大线路负载率 |",
                   "|---|---|---|---:|---:|---:|---:|"])
    for i,r in smoke:
        report.append(f"| {ids[i]} | {mechanisms[i]} | {r['status']} | "
                      f"{r['f1_support']:.6f} | {r['eens']:.6f} | {r['curtailment']:.4f} | "
                      f"{r['max_line_loading_ratio']:.6f} |")
    report.extend(["", "质检通过。25 条抽样结果仅记录于本报告。", ""])
    (out/"synthesis_audit_report.md").write_text("\n".join(report), encoding="utf-8")
    plot_results(out, curves, mechanisms, stats, config)


def main():
    _, config, baseline = load_source()
    limits = sampling_limits(config)
    curves, mechanisms, stats = generate(SEED, baseline, limits)
    rng = np.random.default_rng(SEED+1)
    split = stratified_split(mechanisms, rng)
    print("Generated", curves.shape, "starting 25 train-only LP checks", flush=True)
    smoke, seconds = run_smoke(curves, mechanisms, split, rng)
    for i, r in smoke:
        print(mechanisms[i], i+1, r, flush=True)
    if not all(r["feasible"] and r["risk_optimal"] for _, r in smoke):
        raise RuntimeError("Smoke test contains an infeasible or uncertified LP")
    tol = config["risk_definition"]
    triggered = [(i, r["f1_support"] > tol["f1_support_tolerance"] or r["eens"] > tol["eens_tolerance"])
                 for i, r in smoke]
    normal_safe = sum(not risky for i, risky in triggered if mechanisms[i] == "normal")
    extreme_risky = sum(risky for i, risky in triggered if mechanisms[i].startswith("extreme_"))
    collapse = any(r["eens"] > .05*stats[i,7] for i, r in smoke)
    print(f"LP smoke {seconds:.1f}s, normal safe {normal_safe}/10, extreme risky {extreme_risky}/10", flush=True)
    if normal_safe < 8 or extreme_risky < 7 or collapse:
        raise RuntimeError(f"Smoke test gate failed (collapse={collapse})")
    results = ROOT/"results"
    results.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=results) as folder:
        out = Path(folder)
        write_outputs(out, curves, mechanisms, stats, split, smoke, seconds, baseline, config, limits)
        for artifact in out.iterdir():
            artifact.replace(results/artifact.name)
    print("Published all five Stage 2.1 artifacts", flush=True)


if __name__ == "__main__":
    main()
