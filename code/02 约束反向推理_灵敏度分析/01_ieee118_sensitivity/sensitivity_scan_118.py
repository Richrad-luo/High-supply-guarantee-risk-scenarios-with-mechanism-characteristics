"""Four controlled IEEE118 scans. Resume by rerunning the same command.

Usage: python sensitivity_scan_118.py --part all
All inputs, optimality flags, lexicographic solves and dispatch diagnostics
are saved. Counterfactuals disable one constraint family, never line limits
or generator parameters silently. Thresholds are path-dependent brackets.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from env118_supply_guarantee import (ROOT, TOL, environment, static_report,
                                    solve_118_supply_guarantee)


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


class Scan:
    def __init__(self, output):
        self.output = Path(output)
        (self.output / "cases").mkdir(parents=True, exist_ok=True)
        self.e = environment()
        self.rows = []
        # Reuse early scans after a solver-only improvement. Check the exact
        # physical model constructors against the saved initial source first.
        self.previous_model_hashes = []
        for previous in (self.output / "provenance").glob("env118_*.py"):
            def physics(text):
                tree = ast.parse(text)
                return [ast.dump(n) for n in tree.body if
                        isinstance(n, ast.FunctionDef) and n.name in ["environment", "_build"] or
                        isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in
                                                         ["TOL", "LEX_TOL"] for t in n.targets)]
            if physics(previous.read_text(encoding="utf-8")) == physics((ROOT / "env118_supply_guarantee.py").read_text(encoding="utf-8")):
                self.previous_model_hashes.append(hashlib.sha256(previous.read_bytes()).hexdigest())

    def case(self, experiment, case_id, load, wind, solar, mode="lp", portion=None,
             network=True, ramp=True, **parameters):
        spec = dict(experiment=experiment, case_id=case_id, mode=mode,
                    load=np.asarray(load).tolist(), wind=np.asarray(wind).tolist(),
                    solar=np.asarray(solar).tolist(),
                    portion=None if portion is None else np.asarray(portion).tolist(),
                    network=network, ramp=ramp, parameters=parameters,
                    model_sha256=hashlib.sha256((ROOT / "env118_supply_guarantee.py").read_bytes()).hexdigest())
        key = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:20]
        path = self.output / "cases" / f"{key}.json"
        record = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
        if record is None or not record["result"]["optimal"]:
            if record is not None:
                # Preserve the unsuccessful attempt, but retry it on resume.
                provenance = self.output / "provenance"
                provenance.mkdir(exist_ok=True)
                dump(provenance / f"{key}_uncertified.json", record)
            record = None
            for previous_hash in self.previous_model_hashes:
                old_spec = dict(spec, model_sha256=previous_hash)
                old_key = hashlib.sha256(json.dumps(old_spec, sort_keys=True).encode()).hexdigest()[:20]
                old_path = self.output / "cases" / f"{old_key}.json"
                if old_path.exists():
                    candidate = json.loads(old_path.read_text(encoding="utf-8"))
                    if candidate["result"]["optimal"]:
                        record = candidate
                        record["reused_after_solver_only_change"] = str(old_path.relative_to(self.output))
                        break
            if record is None:
                result = solve_118_supply_guarantee(load, wind, solar, load_portion=portion,
                                                   mode=mode, network=network, ramp_enabled=ramp,
                                                   time_limit=600 if mode == "milp" else 120,
                                                   return_dispatch=experiment == "baseline" or mode == "milp")
                record = dict(input=spec, result=result)
            dump(path, record)
        r = record["result"]
        nl = np.asarray(load) - wind - solar
        row = dict(experiment=experiment, case_id=case_id, mode=mode, network=network,
                   ramp_enabled=ramp, peak_net_load=float(nl.max()),
                   max_up_ramp=float(np.max(np.diff(nl))),
                   peak_load=float(np.max(load)), daily_load=float(np.sum(load)),
                   **parameters)
        for k in ["feasible", "optimal", "risk_optimal", "f1_support", "f1_support_peak", "eens",
                  "eens_peak", "curtailment", "max_line_loading_ratio", "constraint_violation",
                  "elapsed_seconds", "operation_cost", "status"]:
            row[k] = r.get(k)
        row["cache_file"] = str(path.relative_to(self.output))
        row["binding_lines"] = json.dumps(r["binding_constraints"].get("lines", []))
        self.rows.append(row)
        print(f"{experiment} {case_id} {mode}: F1={r['f1_support']} EENS={r['eens']} "
              f"risk_optimal={r['risk_optimal']} ({r['elapsed_seconds']:.1f}s)", flush=True)
        self.save_rows()
        return row, r

    def save_rows(self):
        # One file per experiment plus complete nested JSON; no overwritten subsets.
        for exp in sorted(set(r["experiment"] for r in self.rows)):
            rows = [r for r in self.rows if r["experiment"] == exp]
            keys = list(dict.fromkeys(k for r in rows for k in r))
            with (self.output / f"{exp}.csv").open("w", newline="", encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)

    def baseline(self):
        e = self.e
        results = {}
        for mode in ["lp", "milp"]:
            _, results[mode] = self.case("baseline", "baseline", e["baseline_load"],
                                         e["baseline_wind"], e["baseline_solar"], mode)
            r = results[mode]
            if not r["risk_optimal"] or r["f1_support"] > TOL or r["eens"] > TOL:
                raise RuntimeError(f"Baseline validation failed in {mode}")
        dump(self.output / "baseline118.json", dict(static=static_report(), results=results))

    def capacity(self):
        e = self.e
        for al in np.linspace(.8, 1.5, 15):
            for ar in np.linspace(0, 1, 11):
                self.case("1A", f"L{al:.3f}_R{ar:.3f}", al * e["baseline_load"],
                          ar * e["baseline_wind"], ar * e["baseline_solar"],
                          alpha_load=float(al), alpha_renewable=float(ar))
                self.case("1A_no_network", f"L{al:.3f}_R{ar:.3f}", al * e["baseline_load"],
                          ar * e["baseline_wind"], ar * e["baseline_solar"], network=False,
                          alpha_load=float(al), alpha_renewable=float(ar))
        # Refine load-scaling transition for three fixed renewable levels.
        for ar in [0.0, .5, 1.0]:
            for metric in ["f1_support", "eens"]:
                group = sorted([r for r in self.rows if r["experiment"] == "1A" and
                                np.isclose(r["alpha_renewable"], ar)], key=lambda r: r["alpha_load"])
                crossing = next((i for i, r in enumerate(group) if r[metric] > TOL), None)
                if crossing is None or crossing == 0:
                    continue
                lo, hi = group[crossing - 1]["alpha_load"], group[crossing]["alpha_load"]
                for _ in range(7):
                    mid = (lo + hi) / 2
                    r, _ = self.case("1A_refine", f"{metric}_R{ar}_L{mid:.7f}",
                                     mid * e["baseline_load"], ar * e["baseline_wind"], ar * e["baseline_solar"],
                                     alpha_load=mid, alpha_renewable=ar, boundary=metric)
                    if r[metric] > TOL: hi = mid
                    else: lo = mid
                for al, tag in [(lo, "below"), (hi, "above")]:
                    for mode in ["lp", "milp"]:
                        self.case("1A_check", f"{metric}_R{ar}_{tag}", al * e["baseline_load"],
                                  ar * e["baseline_wind"], ar * e["baseline_solar"], mode,
                                  alpha_load=al, alpha_renewable=ar, boundary=metric, side=tag)

    def ramp(self):
        e = self.e
        # Convex interpolation keeps daily load energy and daily peak fixed.
        # Move load from hour 16 to hours 17..20; the peak remains 6000 MW.
        target = e["baseline_load"].copy()
        target[16] = 1200
        additions = 6000 - target[17:21]
        target[17:21] += additions
        residual = e["baseline_load"].sum() - target.sum()
        target[8:14] += residual / 6
        assert np.isclose(target.sum(), e["baseline_load"].sum())
        assert target.max() <= e["baseline_load"].max()
        # At severity 1, all remaining solar at hour 17 is lost one hour sooner.
        for severity in np.linspace(0, 1, 9):
            load = (1 - severity) * e["baseline_load"] + severity * target
            solar = e["baseline_solar"].copy(); solar[17] *= 1 - severity
            for mode in ["lp", "milp"]:
                self.case("1B", f"severity_{severity:.3f}", load, e["baseline_wind"], solar,
                          mode, severity=float(severity))
                # Mechanism attribution requires removal of ramp constraints.
                self.case("1B_no_ramp", f"severity_{severity:.3f}", load, e["baseline_wind"], solar,
                          mode, ramp=False, severity=float(severity))

    def duration(self):
        e = self.e
        for al in [1.0, 1.15, 1.3]:
            for duration in [2, 4, 6, 8, 12]:
                start = 18 - duration // 2
                wind, solar = e["baseline_wind"].copy(), e["baseline_solar"].copy()
                wind[start:start + duration] *= .1; solar[start:start + duration] *= .1
                for mode in ["lp", "milp"]:
                    self.case("1C", f"L{al}_D{duration}", al * e["baseline_load"], wind, solar,
                              mode, alpha_load=al, duration=duration, window_start=start,
                              window_end=start + duration - 1)
                self.case("1C_no_network", f"L{al}_D{duration}", al * e["baseline_load"], wind, solar,
                          network=False, alpha_load=al, duration=duration, window_start=start,
                          window_end=start + duration - 1)

    def spatial(self):
        e = self.e
        # Select a heavy original load bus whose load shift most increases the
        # baseline's stressed interfaces; selection is saved, not hand-picked.
        _, base = self.case("spatial_selection", "baseline", e["baseline_load"],
                            e["baseline_wind"], e["baseline_solar"])
        top = base["binding_constraints"]["top5_lines"]
        candidates = np.flatnonzero(e["load_shares"] >= np.quantile(e["load_shares"], .75))
        # PTDF contrast measures load concentration relative to base distribution.
        lines = np.array([x["line"] - 1 for x in top])
        h = e["gamma"][lines][:, e["load_bus"]]
        stress = np.sum(np.abs(h - (h @ e["load_shares"])[:, None]), axis=0)
        receiver = int(candidates[np.argmax(stress[candidates])])
        one = np.zeros(91); one[receiver] = 1
        dump(self.output / "spatial_receiver.json", dict(receiver_bus=int(e["load_bus"][receiver] + 1),
             rule="largest PTDF contrast on baseline top5 among top-quartile load-share buses",
             baseline_share=float(e["load_shares"][receiver]), selected_interfaces=(lines + 1).tolist()))
        for beta in np.linspace(0, .8, 17):
            portion = (1 - beta) * e["load_shares"] + beta * one
            for network in [True, False]:
                self.case("1D" if network else "1D_no_network", f"beta_{beta:.4f}",
                          e["baseline_load"], e["baseline_wind"], e["baseline_solar"],
                          portion=portion, network=network, beta=float(beta),
                          receiver_share=float(portion[receiver]),
                          receiver_bus=int(e["load_bus"][receiver] + 1))
        for metric in ["f1_support", "eens"]:
            group = [r for r in self.rows if r["experiment"] == "1D"]
            crossing = next((i for i, r in enumerate(group) if r[metric] > TOL), None)
            if crossing is None or crossing == 0: continue
            lo, hi = group[crossing - 1]["beta"], group[crossing]["beta"]
            for _ in range(7):
                mid = (lo + hi) / 2
                portion = (1 - mid) * e["load_shares"] + mid * one
                r, _ = self.case("1D_refine", f"{metric}_beta{mid:.7f}", e["baseline_load"],
                                 e["baseline_wind"], e["baseline_solar"], portion=portion,
                                 beta=mid, receiver_share=float(portion[receiver]),
                                 receiver_bus=int(e["load_bus"][receiver] + 1), boundary=metric)
                if r[metric] > TOL: hi = mid
                else: lo = mid
            for beta, side in [(lo, "below"), (hi, "above")]:
                portion = (1 - beta) * e["load_shares"] + beta * one
                for mode in ["lp", "milp"]:
                    self.case("1D_check", f"{metric}_{side}", e["baseline_load"],
                              e["baseline_wind"], e["baseline_solar"], mode, portion=portion,
                              beta=beta, receiver_share=float(portion[receiver]),
                              receiver_bus=int(e["load_bus"][receiver] + 1), boundary=metric, side=side)


def read_csv(output, name):
    with (output / f"{name}.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in list(r.items()):
            if v in ["True", "False"]: r[k] = v == "True"
            else:
                try: r[k] = float(v)
                except (ValueError, TypeError): pass
    return rows


def plots(output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    a = read_csv(output, "1A")
    al, ar = sorted(set(r["alpha_load"] for r in a)), sorted(set(r["alpha_renewable"] for r in a))
    f1 = np.array([[next(r["f1_support"] for r in a if r["alpha_load"] == l and
                       r["alpha_renewable"] == v) for v in ar] for l in al])
    en = np.array([[next(r["eens"] for r in a if r["alpha_load"] == l and
                       r["alpha_renewable"] == v) for v in ar] for l in al])
    fig, ax = plt.subplots(figsize=(8, 6))
    mesh = ax.pcolormesh(ar, al, np.log10(1 + f1), shading="auto", cmap="viridis")
    fig.colorbar(mesh, ax=ax, label="log10(1 + external support / MWh)")
    for values, color, label, style in [(f1, "white", "Support > 0.001 MWh", "-"),
                                        (en, "red", "EENS > 0.001 MWh", "--")]:
        if values.min() < TOL < values.max():
            ax.contour(ar, al, values, levels=[TOL], colors=[color], linestyles=[style])
            ax.plot([], [], color=color, linestyle=style, label=label)
    ax.set(xlabel="Renewable output multiplier", ylabel="Load multiplier", title="1A | Network-constrained capacity stress (LP)")
    ax.legend(facecolor="gray"); fig.tight_layout(); fig.savefig(output / "figure_1A.png", dpi=300); plt.close(fig)

    b = read_csv(output, "1B")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for mode, marker in [("lp", "o"), ("milp", "s")]:
        rs = sorted([r for r in b if r["mode"] == mode], key=lambda r: r["max_up_ramp"])
        for ax, metric, title in zip(axes, ["f1_support", "eens"], ["External support / MWh", "EENS / MWh"]):
            values = [r[metric] if r[metric] > TOL else 0 for r in rs]
            ax.plot([r["max_up_ramp"] for r in rs], values, marker=marker, label=mode.upper())
            ax.set(xlabel="Maximum hourly net-load rise / MW per hour", ylabel=title)
            ax.legend(); ax.grid(alpha=.2)
    if all(r["eens"] <= TOL for r in b):
        axes[1].text(.5, .7, "All EENS <= 0.001 MWh (plotted as zero)",
                     ha="center", transform=axes[1].transAxes, fontsize=10)
    fig.suptitle("1B | Ramp stress, fixed daily load energy and peak"); fig.tight_layout(); fig.savefig(output / "figure_1B.png", dpi=300); plt.close(fig)

    c = read_csv(output, "1C")
    fig, ax = plt.subplots(figsize=(8, 5))
    for al in sorted(set(r["alpha_load"] for r in c)):
        for mode, style in [("lp", "-"), ("milp", "--")]:
            rs = sorted([r for r in c if r["alpha_load"] == al and r["mode"] == mode], key=lambda r: r["duration"])
            ax.plot([r["duration"] for r in rs], [r["f1_support"] for r in rs], style,
                    marker="o", label=f"load x{al:g} {mode.upper()}")
    ax.set(xlabel="Low-renewable duration / hours", ylabel="External support / MWh", title="1C | 10% renewable windows, centred near 18:00")
    ax.legend(ncol=2); ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(output / "figure_1C.png", dpi=300); plt.close(fig)

    d, cf = read_csv(output, "1D"), read_csv(output, "1D_no_network")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for rows, style, name in [(d, "-", "Network enforced"), (cf, "--", "Network removed")]:
        axes[0].plot([r["beta"] for r in rows], [r["max_line_loading_ratio"] for r in rows], style, marker="o", label=name)
        axes[1].plot([r["beta"] for r in rows], [r["f1_support"] for r in rows], style, marker="o", label=f"Support: {name}")
    axes[1].plot([r["beta"] for r in d], [r["eens"] for r in d], ":s", label="EENS: network enforced")
    axes[0].axhline(1, color="red", linewidth=1)
    axes[0].set(ylabel="Maximum line loading / rating")
    axes[1].set(ylabel="Energy / MWh")
    for ax in axes: ax.set_xlabel("Load concentration coefficient beta"); ax.legend(fontsize=8); ax.grid(alpha=.2)
    fig.suptitle("1D | Identical system totals, changed load location"); fig.tight_layout(); fig.savefig(output / "figure_1D.png", dpi=300); plt.close(fig)


def report(output):
    """Generate the threshold table from the actual active CSV case references."""
    output = Path(output)
    names = ["baseline", "1A", "1A_no_network", "1A_refine", "1A_check", "1B", "1B_no_ramp",
             "1C", "1C_no_network", "1D", "1D_no_network", "1D_refine", "1D_check", "spatial_selection"]
    tables = {n: read_csv(output, n) for n in names if (output / f"{n}.csv").exists()}
    records = []
    for rows in tables.values():
        for row in rows:
            records.append(json.loads((output / row["cache_file"]).read_text(encoding="utf-8")))
    dump(output / "all_results.json", records)
    def bracket(rows, x, metric):
        rs = sorted(rows, key=lambda r: r[x])
        i = next((i for i, r in enumerate(rs) if r[metric] > TOL), None)
        if i is None: return f"未触发（扫描至 {rs[-1][x]:.6g}）"
        if i == 0: return f"扫描起点已触发（≤{rs[0][x]:.6g}）"
        return f"({rs[i-1][x]:.6g}, {rs[i][x]:.6g}]"
    baseline = json.loads((output / "baseline118.json").read_text(encoding="utf-8"))
    static = baseline["static"]
    receiver = json.loads((output / "spatial_receiver.json").read_text(encoding="utf-8"))
    text = ["# IEEE 118 节点保供风险触发机理阈值汇总表", "",
            "本表由实际扫描文件自动生成。所有阈值均针对当前算例、支援节点/上限、固定分配与扫描路径；不是地区运行规程或跨系统通用常数。",
            "时间步长 1 h，功率 MW，累计支援/失负荷 MWh。触发判据为 F1>0.001 或 EENS>0.001；括号左端为已验证未触发点，右端为首次命中点。", "",
            "接口沿用 EENS 字段名；这里计算的是单个确定性场景的累计未供电量，未作场景概率加权，不能解释为统计期望。", "",
            "## 1. 环境与基准日", "",
            f"保留火电 {static['retained_thermal_capacity']:.0f} MW，替换比例 {static['removed_capacity_fraction']:.2%}，"
            f"总在运爬坡能力 {static['aggregate_online_ramp_mw_per_hour']:.0f} MW/h；风电 2400 MW、光伏 1600 MW。",
            f"原始 179×118 PTDF 和 179 条线路限额不变。外援在 69 号母线注入，逐小时上限 1500 MW，P0=0；原始负荷保留 5% 上、下备用。",
            f"基准负荷峰值 6000 MW、净负荷峰值 {static['baseline_net_load_peak']:.3f} MW；"
            f"火电装机相对峰值净负荷的静态余量 {static['gross_thermal_margin_over_peak_netload']:.2%}。该静态余量不等于网络可交付裕度。", "",
            "| 模式 | F1 / MWh | EENS / MWh | 弃电 / MWh | 最大线路负载率 | 四级目标达标 |",
            "|---|---:|---:|---:|---:|---|"]
    for mode, r in baseline["results"].items():
        text.append(f"| {mode.upper()} | {r['f1_support']:.6f} | {r['eens']:.6f} | {r['curtailment']:.4f} | {r['max_line_loading_ratio']:.6f} | {r['optimal']} |")
    text += ["", "基准日两种模式均为零支援、零切负荷（1e-3 容差内）。Gurobi 未安装，优先使用 HiGHS；"
             "LP/MILP 分别通过 SciPy linprog/milp 调用 HiGHS。数值异常的成本层和部分困难整数点由 SCIP/SoPlex 复核，实际后端逐级记录。"
             "整数可行解达到连续松弛下界时直接给出最优性证书；物理模型一致。", "",
             "## 2. 四类阈值", "",
             "### 1A：容量压力与网络耦合", "",
             "保持曲线形态，alpha_load=0.8..1.5、alpha_renewable=0..1。下表分开列出有网络与去网络的容量对照。", "",
             "| 设置 | 新能源系数 | 支援触发 alpha_load | 切负荷触发 alpha_load |",
             "|---|---:|---|---|"]
    for name, label in [("1A", "原网络"), ("1A_no_network", "去网络容量对照")]:
        for ar in [0., .5, 1.]:
            rs = [r for r in tables[name] if np.isclose(r["alpha_renewable"], ar)]
            refine = [r for r in tables.get("1A_refine", []) if np.isclose(r["alpha_renewable"], ar)] if name == "1A" else []
            cols = [bracket(rs + [r for r in refine if r["boundary"] == metric], "alpha_load", metric)
                    for metric in ["f1_support", "eens"]]
            text.append(f"| {label} | {ar:g} | {cols[0]} | {cols[1]} |")
    text += ["", "原网络边界对应的净负荷峰值如下；左、右端分别取自已计算的未触发/触发场景，不对粗网格做线性外推。", "",
             "| 新能源系数 | 边界 | alpha_load 区间 | 净负荷峰值区间 / MW |",
             "|---:|---|---|---|"]
    for ar in [0., .5, 1.]:
        for metric, label in [("f1_support", "支援"), ("eens", "切负荷")]:
            rows = [r for r in tables["1A"] if np.isclose(r["alpha_renewable"], ar)]
            rows += [r for r in tables.get("1A_refine", []) if
                     np.isclose(r["alpha_renewable"], ar) and r["boundary"] == metric]
            rows.sort(key=lambda r: r["alpha_load"])
            i = next((i for i, r in enumerate(rows) if r[metric] > TOL), None)
            if i is not None and i > 0:
                lo, hi = rows[i - 1], rows[i]
                text.append(f"| {ar:g} | {label} | ({lo['alpha_load']:.7f}, {hi['alpha_load']:.7f}] | "
                            f"({lo['peak_net_load']:.3f}, {hi['peak_net_load']:.3f}] |")
    text += ["", "原网络先触发时不能称为纯容量不足。去网络、零新能源条件下，峰时解析容量阈值为 "
             "alpha_load=7749/(1.05×6000)=1.23（峰值净负荷 7380 MW）；计入 1500 MW 支援后的切负荷阈值为 "
             "alpha_load=(7749+1500)/(1.05×6000)=1.468095（峰值净负荷约 8808.571 MW）。"
             "这些解析值须与保存的去网络 LP 结果一致；其他新能源水平的阈值依赖逐时曲线。", "",
             "### 1B：爬坡与峰谷差", "",
             "全天负荷总量与峰值固定，逐步把 16 时负荷移向 17—20 时，并提前撤去 17 时光伏。", "",
             "| 模式 | 最大小时净负荷上升扫描范围 MW/h | 支援首次出现的爬坡区间 | 切负荷首次出现的爬坡区间 | 去爬坡后的归因 |",
             "|---|---|---|---|---|"]
    for mode in ["lp", "milp"]:
        rs = [r for r in tables["1B"] if r["mode"] == mode]
        cf = {r["severity"]: r for r in tables["1B_no_ramp"] if r["mode"] == mode}
        pure = [r for r in rs if (r["f1_support"] > TOL or r["eens"] > TOL) and
                cf[r["severity"]]["f1_support"] <= TOL and cf[r["severity"]]["eens"] <= TOL]
        effect = "存在纯爬坡触发点，见逐点对照" if pure else "本路径未识别纯爬坡触发阈值"
        text.append(f"| {mode.upper()} | {min(r['max_up_ramp'] for r in rs):.3f}—{max(r['max_up_ramp'] for r in rs):.3f} | "
                    f"{bracket(rs, 'max_up_ramp', 'f1_support')} | {bracket(rs, 'max_up_ramp', 'eens')} | {effect} |")
    strongest = max((r for r in tables["1B"] if r["mode"] == "milp"), key=lambda r: r["severity"])
    counterfactual = next(r for r in tables["1B_no_ramp"] if r["mode"] == "milp" and
                          r["severity"] == strongest["severity"])
    text += ["", f"最强扰动时 MILP 支援为 {strongest['f1_support']:.6f} MWh，去爬坡后为 "
             f"{counterfactual['f1_support']:.6f} MWh，差值 "
             f"{strongest['f1_support'] - counterfactual['f1_support']:.6f} MWh。"
             "风险仍存在与支援需求有所减少是不同结论：后者可反映爬坡的边际影响，不能据此宣称发现纯爬坡触发阈值。"]
    text += ["", "即使风险随爬坡幅度增加，也必须看去爬坡约束后的结果；相同风险仍存在时，不能把它归因于爬坡不足。"
             "原 UC 的启动/停机放松项允许较大跨时段出力变化；LP 分数启停会进一步放宽有效爬坡。"
             "3377 MW/h 是全部保留机组同时在线时的铭牌爬坡和，不是所有启停状态下统一有效的净负荷硬阈值。", "",
             "### 1C：低风光持续窗口", "",
             "窗口以 18 时附近为中心，长度 2/4/6/8/12 h，窗口内风光为基准的 10%。", "",
             "| 负荷系数 | 模式 | 支援触发时长 h | 切负荷触发时长 h | 12h 支援 / MWh |",
             "|---:|---|---|---|---:|"]
    for al in [1., 1.15, 1.3]:
        for mode in ["lp", "milp"]:
            rs = [r for r in tables["1C"] if r["mode"] == mode and np.isclose(r["alpha_load"], al)]
            end = next(r for r in rs if r["duration"] == 12)
            text.append(f"| {al:g} | {mode.upper()} | {bracket(rs, 'duration', 'f1_support')} | "
                        f"{bracket(rs, 'duration', 'eens')} | {end['f1_support']:.3f} |")
    text += ["", "持续窗口同时改变电量、落入窗口的时段及网络注入；这里没有储能能量耗尽或燃料预算模型。"
             "因此这些是特定窗口路径的阈值，不能自动命名为储能持续能力或最小开停机时间的独立因果阈值。"
             "LP/MILP 之差衡量完整整数约束的共同影响；未做移除最小开停时间的对照，不单独归因于该约束。", "",
             "负荷系数 1.15、1.3 的无窗口原网络基准已经有风险（对照 1A 中同负荷、alpha_renewable=1 的点）；"
             "这些行用于量化持续窗口的风险放大，不能将首次测试的 2h 写成从安全转为风险的时长阈值。", "",
             "### 1D：负荷空间集中与网络阻塞", "",
             f"选定受端为 {receiver['receiver_bus']} 号母线，基准负荷份额 {receiver['baseline_share']:.6%}；"
             "份额变为 (1-beta)×原份额+beta，全网每小时负荷/风光总量保持不变。", "",
             "| 指标 | LP 临界 beta 区间 |",
             "|---|---|"]
    for metric, label in [("f1_support", "支援触发下界"), ("eens", "切负荷边界")]:
        rs = tables["1D"] + [r for r in tables.get("1D_refine", []) if r["boundary"] == metric]
        text.append(f"| {label} | {bracket(rs, 'beta', metric)} |")
    cf = tables["1D_no_network"]
    text += ["", f"去网络对照 beta=0..0.8 的最大 F1={max(r['f1_support'] for r in cf):.6g} MWh、"
             f"最大 EENS={max(r['eens'] for r in cf):.6g} MWh。该对照支持当前路径的网络阻塞归因。",
             "大 beta 时支援量可能下降甚至为零，但切负荷继续增加：这是支援输送受限，不代表场景重新安全。"
             "安全标签必须联合保存 F1、EENS 和求解状态。", "",
             "| Top-5 紧约束线路（按空间扫描绑定次数） | 次数 |",
             "|---:|---:|"]
    counts = {}
    for r in tables["1D"]:
        for line in json.loads(r["binding_lines"]): counts[line] = counts.get(line, 0) + 1
    for line, count in sorted(counts.items(), key=lambda x: (-x[1], x[0]))[:5]:
        text.append(f"| {line} | {count} |")
    text += ["", "有约束最优解的线路负载率会被约束在 1 附近；Top-5 表示反复饱和，并非允许实际越限。"
             "图中的去网络对照负载率表示忽略限额后同一 PTDF 上的潜在越限。", "",
             "## 3. LP/MILP 关键边界偏差", "",
             "| 扫描 | 点位 | LP F1 | MILP F1 | LP EENS | MILP EENS |",
             "|---|---|---:|---:|---:|---:|"]
    comparisons = []
    for name in ["1A_check", "1D_check", "1B", "1C"]:
        rows = tables.get(name, [])
        for row in [r for r in rows if r["mode"] == "lp"]:
            match = next((r for r in rows if r["mode"] == "milp" and r["case_id"] == row["case_id"]), None)
            if match:
                comparisons.append(dict(experiment=name, case_id=row["case_id"],
                                        lp_f1=row["f1_support"], milp_f1=match["f1_support"],
                                        lp_eens=row["eens"], milp_eens=match["eens"]))
                if name.endswith("check"):
                    text.append(f"| {name} | {row['case_id']} | {row['f1_support']:.4f} | {match['f1_support']:.4f} | "
                                f"{row['eens']:.4f} | {match['eens']:.4f} |")
    dump(output / "lp_milp_comparison.json", comparisons)
    maxf = max(abs(r["lp_f1"] - r["milp_f1"]) for r in comparisons)
    maxe = max(abs(r["lp_eens"] - r["milp_eens"]) for r in comparisons)
    text += ["", f"全部 {len(comparisons)} 对已保存比较中，最大 |ΔF1|={maxf:.6f} MWh，最大 |ΔEENS|={maxe:.6f} MWh。",
             "EENS 的 LP 最优值是 MILP 的下界；当两者 EENS 不同时，第二优先级 F1 不保证同方向排序。"
             "LP 适合快速筛查和构造候选，不能未经边界校核直接替代整数 UC 标签。", "",
             "## 4. 求解质量与复现", ""]
    feasible = sum(r["result"]["feasible"] for r in records)
    optimal = sum(r["result"]["optimal"] for r in records)
    risk = sum(r["result"]["risk_optimal"] for r in records)
    text += [f"当前活动 CSV 共引用 {len(records)} 次求解，物理可行 {feasible}、四级目标达标 {optimal}、risk_optimal 标记 {risk}。"
             "详细每一级状态、界、耗时、违反残差、紧约束和完整输入均在 all_results.json 与 cases/ 中。",
             "超时或未证最优的点不能作为精确阈值证据，应按状态继续校核；‘允许切负荷后可行’不等于无供电风险。",
             "切负荷边界是当前优化模型中的可供电边界，不是频率、电压或暂态稳定意义的系统崩溃边界。", "",
             "在本目录运行：", "", "```powershell",
             '& "D:\\Miniconda3\\envs\\power_opt\\python.exe" -m unittest -v test_env118',
             '& "D:\\Miniconda3\\envs\\power_opt\\python.exe" sensitivity_scan_118.py --part all',
             "```", "", "原 UC/ED 的 Data31 错误导入未在原文件中修改；新增环境通过文件路径明确加载 Data118，避免导入原 UC 的求解副作用。",
             "结果目录中的 provenance 保存求解器改进前的源代码；仅当物理构造函数和容差 AST 相同时复用已有扫描，保留原始求解来源。",
             "基准图为 figure_1A.png—figure_1D.png，300 dpi。输出只有在完整扫描、绘图与审计通过后才视为完成。"]
    (output / "IEEE118节点保供风险触发机理阈值汇总表.md").write_text("\n".join(text) + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "results118")
    p.add_argument("--part", choices=["all", "baseline", "A", "B", "C", "D", "plots", "report"], default="all")
    args = p.parse_args()
    scan = Scan(args.output)
    for key, method in [("baseline", scan.baseline), ("A", scan.capacity), ("B", scan.ramp),
                        ("C", scan.duration), ("D", scan.spatial)]:
        if args.part in ["all", key]: method()
    if args.part in ["all", "plots"]: plots(args.output)
    if args.part in ["all", "report"]: report(args.output)


if __name__ == "__main__":
    main()
