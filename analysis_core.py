from __future__ import annotations

import copy
import io
import json
import math
import time
import zipfile
from dataclasses import asdict
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import qmc

from hvac_v3_engine import (
    BuildingSpec,
    HVACConfig,
    simulate_combo,
    synthetic_weather_timeseries,
)

ProgressCallback = Optional[Callable[[int, int, str], None]]

SEVERITIES = ("Mild", "Moderate", "Severe", "High")
STRATEGIES = ("S0", "S1", "S2", "S3")

ABLATION_CASES: Dict[str, Dict[str, object]] = {
    "A0_Full_S3": {
        "description": "Full S3: online setpoint/airflow optimization with condition-based maintenance.",
        "enable_optimization": True,
        "maintenance_mode": "condition_based",
        "optimize_setpoint": True,
        "optimize_airflow": True,
        "objective_mode": "full",
    },
    "A1_No_online_optimization": {
        "description": "Fixed nominal controls with the S3 condition-based maintenance logic.",
        "enable_optimization": False,
        "maintenance_mode": "condition_based",
        "optimize_setpoint": False,
        "optimize_airflow": False,
        "objective_mode": "full",
    },
    "A2_Scheduled_maintenance": {
        "description": "S3 online control retained, but condition-based maintenance replaced by the S2 schedule.",
        "enable_optimization": True,
        "maintenance_mode": "scheduled",
        "optimize_setpoint": True,
        "optimize_airflow": True,
        "objective_mode": "full",
    },
    "A3_No_degradation_objective": {
        "description": "Full S3 with the degradation term removed and remaining active weights renormalized.",
        "enable_optimization": True,
        "maintenance_mode": "condition_based",
        "optimize_setpoint": True,
        "optimize_airflow": True,
        "objective_mode": "no_degradation",
    },
    "A4_No_comfort_objective": {
        "description": "Full S3 with the comfort term removed and remaining active weights renormalized.",
        "enable_optimization": True,
        "maintenance_mode": "condition_based",
        "optimize_setpoint": True,
        "optimize_airflow": True,
        "objective_mode": "no_comfort",
    },
    "A5_Setpoint_only": {
        "description": "Condition-based S3 with only setpoint optimization; airflow is fixed at 1.0.",
        "enable_optimization": True,
        "maintenance_mode": "condition_based",
        "optimize_setpoint": True,
        "optimize_airflow": False,
        "objective_mode": "full",
    },
    "A6_Airflow_only": {
        "description": "Condition-based S3 with only airflow optimization; setpoint is fixed at the nominal value.",
        "enable_optimization": True,
        "maintenance_mode": "condition_based",
        "optimize_setpoint": False,
        "optimize_airflow": True,
        "objective_mode": "full",
    },
    "A7_Energy_only": {
        "description": "Condition-based S3 minimizing the energy term only.",
        "enable_optimization": True,
        "maintenance_mode": "condition_based",
        "optimize_setpoint": True,
        "optimize_airflow": True,
        "objective_mode": "energy_only",
    },
}

UNCERTAINTY_SPECS: Dict[str, Tuple[float, float]] = {
    "occupancy_multiplier": (0.80, 1.20),
    "lighting_multiplier": (0.85, 1.15),
    "equipment_multiplier": (0.85, 1.15),
    "infiltration_multiplier": (0.80, 1.20),
    "cop_multiplier": (0.95, 1.05),
    "fouling_multiplier": (0.70, 1.30),
    "dust_multiplier": (0.70, 1.30),
    "clogging_multiplier": (0.80, 1.20),
    "temperature_bias_C": (-2.0, 2.0),
    "tariff_multiplier": (0.75, 1.25),
}

SUMMARY_FIELDS = {
    "energy_MWh": "Total Energy MWh",
    "total_cost_USD": "Total Cost USD",
    "co2_tonne": "Total CO2 tonne",
    "mean_COP": "Mean COP",
    "mean_degradation": "Mean Degradation Index",
    "mean_comfort_C": "Mean Comfort Deviation C",
    "occupied_discomfort_days": "Occupied Discomfort Days",
    "filter_events": "Filter Replacements count",
    "hx_events": "HX Cleanings count",
}


def default_building() -> BuildingSpec:
    return BuildingSpec(
        building_type="Educational / University building",
        location="New Mansoura, Egypt",
        conditioned_area_m2=17984.4,
        floors=4,
        n_spaces=310,
        occupancy_density_p_m2=0.11,
        lighting_w_m2=10.0,
        equipment_w_m2=8.0,
        airflow_m3h_m2=4.0,
        infiltration_ach=0.5,
        sensible_w_per_person=75.0,
        cooling_intensity_w_m2=150.0,
        heating_intensity_w_m2=75.0,
        wall_u=4.14,
        roof_u=4.14,
        window_u=2.7,
        shgc=0.35,
        glazing_ratio=0.30,
    )


def default_config(years: int = 1, apo_pop: int = 6, apo_iters: int = 3) -> HVACConfig:
    return HVACConfig(
        years=int(years),
        days_per_year=365,
        hvac_system_type="Chiller_AHU",
        COP_COOL_NOM=4.5,
        COP_HEAT_NOM=3.2,
        TIME_STEP_HOURS=24.0,
        T_SET=23.0,
        T_SP_MIN=21.0,
        T_SP_MAX=26.0,
        AF_MIN=0.55,
        AF_MAX=1.0,
        APO_POP=int(apo_pop),
        APO_ITERS=int(apo_iters),
        degradation_model="physics",
    )


def clone_building(bldg: BuildingSpec) -> BuildingSpec:
    return BuildingSpec(**asdict(bldg))


def clone_config(cfg: HVACConfig) -> HVACConfig:
    return HVACConfig(**asdict(cfg))


def _renormalize_weights(cfg: HVACConfig, active: Sequence[str]) -> None:
    mapping = {
        "energy": "W_ENERGY",
        "degradation": "W_DEGRAD",
        "comfort": "W_COMFORT",
        "carbon": "W_CARBON",
    }
    values = {name: max(float(getattr(cfg, mapping[name])), 0.0) if name in active else 0.0 for name in mapping}
    total = sum(values.values())
    if total <= 0:
        raise ValueError("At least one objective weight must remain active.")
    for name, attr in mapping.items():
        setattr(cfg, attr, values[name] / total)


def configure_ablation_case(base_cfg: HVACConfig, case_name: str) -> HVACConfig:
    if case_name not in ABLATION_CASES:
        raise KeyError(f"Unknown ablation case: {case_name}")
    spec = ABLATION_CASES[case_name]
    cfg = clone_config(base_cfg)
    cfg.ABLATION_ENABLE_ONLINE_OPTIMIZATION = bool(spec["enable_optimization"])
    cfg.ABLATION_MAINTENANCE_MODE = str(spec["maintenance_mode"])
    cfg.ABLATION_OPTIMIZE_SETPOINT = bool(spec["optimize_setpoint"])
    cfg.ABLATION_OPTIMIZE_AIRFLOW = bool(spec["optimize_airflow"])
    cfg.ABLATION_FIXED_SETPOINT_C = float(cfg.T_SET)
    cfg.ABLATION_FIXED_AIRFLOW = 1.0

    objective_mode = str(spec["objective_mode"])
    if objective_mode == "no_degradation":
        _renormalize_weights(cfg, ("energy", "comfort", "carbon"))
    elif objective_mode == "no_comfort":
        _renormalize_weights(cfg, ("energy", "degradation", "carbon"))
    elif objective_mode == "energy_only":
        cfg.W_ENERGY, cfg.W_DEGRAD, cfg.W_COMFORT, cfg.W_CARBON = 1.0, 0.0, 0.0, 0.0
    elif objective_mode != "full":
        raise ValueError(f"Unsupported objective mode: {objective_mode}")
    return cfg


def _audit_daily(daily: pd.DataFrame) -> Tuple[bool, str]:
    required = ["accepted_degradation_state_updates", "state_update_consistency_flag"]
    missing = [c for c in required if c not in daily.columns]
    if missing:
        return False, f"Missing corrected-state audit columns: {', '.join(missing)}"
    ok_updates = bool((pd.to_numeric(daily["accepted_degradation_state_updates"], errors="coerce") == 1).all())
    ok_flag = bool((pd.to_numeric(daily["state_update_consistency_flag"], errors="coerce") == 1).all())
    return ok_updates and ok_flag, "passed" if (ok_updates and ok_flag) else "one or more rows failed the state-update audit"


def _summary_row(
    summary: Dict[str, object],
    daily: pd.DataFrame,
    *,
    run_type: str,
    case_or_strategy: str,
    severity: str,
    seed: int,
    runtime_seconds: float,
    sample_id: Optional[int] = None,
) -> Dict[str, object]:
    audit_ok, audit_note = _audit_daily(daily)
    row: Dict[str, object] = {
        "run_type": run_type,
        "case_or_strategy": case_or_strategy,
        "severity": severity,
        "seed": int(seed),
        "sample_id": sample_id,
        "runtime_seconds": float(runtime_seconds),
        "maintenance_cost_USD": float(pd.to_numeric(daily.get("maintenance_cost_usd", 0.0), errors="coerce").fillna(0.0).sum()) if isinstance(daily, pd.DataFrame) else np.nan,
        "state_update_audit_passed": bool(audit_ok),
        "state_update_audit_note": audit_note,
    }
    for out_name, summary_name in SUMMARY_FIELDS.items():
        row[out_name] = float(summary[summary_name])
    row["total_maintenance_events"] = int(row["filter_events"] + row["hx_events"])
    return row


def run_ablation(
    building: BuildingSpec,
    config: HVACConfig,
    cases: Sequence[str],
    severities: Sequence[str],
    seeds: Sequence[int],
    climate: str = "C0_Baseline",
    progress: ProgressCallback = None,
) -> pd.DataFrame:
    weather = synthetic_weather_timeseries(config.TIME_STEP_HOURS, random_state=42)
    rows: List[Dict[str, object]] = []
    total = len(cases) * len(severities) * len(seeds)
    current = 0
    for case in cases:
        case_cfg = configure_ablation_case(config, case)
        for severity in severities:
            for seed in seeds:
                current += 1
                if progress:
                    progress(current, total, f"{case} | {severity} | seed {seed}")
                start = time.perf_counter()
                daily, _, summary = simulate_combo(
                    strategy="S3",
                    severity=severity,
                    climate_name=climate,
                    bldg=building,
                    base_cfg=case_cfg,
                    base_weather=weather,
                    random_state=int(seed),
                    degradation_model="physics",
                )
                rows.append(_summary_row(
                    summary,
                    daily,
                    run_type="ablation",
                    case_or_strategy=case,
                    severity=severity,
                    seed=int(seed),
                    runtime_seconds=time.perf_counter() - start,
                ))
    return pd.DataFrame(rows)


def run_strategy_benchmarks(
    building: BuildingSpec,
    config: HVACConfig,
    strategies: Sequence[str],
    severities: Sequence[str],
    seeds: Sequence[int],
    climate: str = "C0_Baseline",
    progress: ProgressCallback = None,
) -> pd.DataFrame:
    weather = synthetic_weather_timeseries(config.TIME_STEP_HOURS, random_state=42)
    rows: List[Dict[str, object]] = []
    total = len(strategies) * len(severities) * len(seeds)
    current = 0
    for strategy in strategies:
        for severity in severities:
            for seed in seeds:
                current += 1
                if progress:
                    progress(current, total, f"{strategy} | {severity} | seed {seed}")
                start = time.perf_counter()
                daily, _, summary = simulate_combo(
                    strategy=strategy,
                    severity=severity,
                    climate_name=climate,
                    bldg=building,
                    base_cfg=config,
                    base_weather=weather,
                    random_state=int(seed),
                    degradation_model="physics",
                )
                rows.append(_summary_row(
                    summary,
                    daily,
                    run_type="benchmark",
                    case_or_strategy=strategy,
                    severity=severity,
                    seed=int(seed),
                    runtime_seconds=time.perf_counter() - start,
                ))
    return pd.DataFrame(rows)


def summarize_ablation(raw: pd.DataFrame) -> pd.DataFrame:
    numeric = [
        "energy_MWh", "mean_comfort_C", "occupied_discomfort_days", "mean_degradation",
        "filter_events", "hx_events", "maintenance_cost_USD", "total_cost_USD", "co2_tonne",
        "mean_COP", "runtime_seconds",
    ]
    grouped = raw.groupby(["case_or_strategy", "severity"], as_index=False)[numeric].agg(["mean", "std"])
    grouped.columns = ["_".join(c).rstrip("_") if isinstance(c, tuple) else c for c in grouped.columns]
    grouped = grouped.reset_index(drop=True)

    full = raw[raw["case_or_strategy"] == "A0_Full_S3"].groupby("severity")[numeric].mean()
    if not full.empty:
        for metric in ["energy_MWh", "mean_degradation", "maintenance_cost_USD", "total_cost_USD", "co2_tonne"]:
            penalties = []
            for _, row in grouped.iterrows():
                base = float(full.loc[row["severity"], metric])
                value = float(row[f"{metric}_mean"])
                penalties.append(100.0 * (value - base) / base if abs(base) > 1e-12 else np.nan)
            grouped[f"{metric}_penalty_vs_full_S3_pct"] = penalties
        comfort_abs = []
        for _, row in grouped.iterrows():
            base = float(full.loc[row["severity"], "mean_comfort_C"])
            comfort_abs.append(float(row["mean_comfort_C_mean"]) - base)
        grouped["comfort_absolute_change_vs_full_S3_C"] = comfort_abs
    return grouped


def generate_lhs_samples(n_samples: int, seed: int = 42) -> pd.DataFrame:
    names = list(UNCERTAINTY_SPECS)
    sampler = qmc.LatinHypercube(d=len(names), seed=seed)
    unit = sampler.random(n=n_samples)
    lower = np.array([UNCERTAINTY_SPECS[n][0] for n in names], dtype=float)
    upper = np.array([UNCERTAINTY_SPECS[n][1] for n in names], dtype=float)
    values = qmc.scale(unit, lower, upper)
    frame = pd.DataFrame(values, columns=names)
    frame.insert(0, "sample_id", np.arange(1, n_samples + 1, dtype=int))
    return frame


def apply_uncertainty_sample(
    base_building: BuildingSpec,
    base_config: HVACConfig,
    base_weather: pd.DataFrame,
    sample: pd.Series,
) -> Tuple[BuildingSpec, HVACConfig, pd.DataFrame]:
    bldg = clone_building(base_building)
    cfg = clone_config(base_config)
    weather = base_weather.copy()

    bldg.occupancy_density_p_m2 *= float(sample["occupancy_multiplier"])
    bldg.lighting_w_m2 *= float(sample["lighting_multiplier"])
    bldg.equipment_w_m2 *= float(sample["equipment_multiplier"])
    bldg.infiltration_ach *= float(sample["infiltration_multiplier"])
    cfg.COP_COOL_NOM *= float(sample["cop_multiplier"])
    cfg.COP_HEAT_NOM *= float(sample["cop_multiplier"])
    cfg.B_FOUL *= float(sample["fouling_multiplier"])
    cfg.DUST_RATE *= float(sample["dust_multiplier"])
    cfg.K_CLOG *= float(sample["clogging_multiplier"])
    cfg.E_PRICE *= float(sample["tariff_multiplier"])

    bias = float(sample["temperature_bias_C"])
    for col in ("T_mean_C", "T_max_C"):
        if col in weather.columns:
            weather[col] = pd.to_numeric(weather[col], errors="coerce") + bias
    return bldg, cfg, weather


def run_robustness(
    building: BuildingSpec,
    config: HVACConfig,
    samples: pd.DataFrame,
    strategies: Sequence[str],
    severities: Sequence[str],
    climate: str = "C0_Baseline",
    seed: int = 42,
    progress: ProgressCallback = None,
) -> pd.DataFrame:
    base_weather = synthetic_weather_timeseries(config.TIME_STEP_HOURS, random_state=seed)
    rows: List[Dict[str, object]] = []
    total = len(samples) * len(strategies) * len(severities)
    current = 0
    for _, sample in samples.iterrows():
        bldg_s, cfg_s, weather_s = apply_uncertainty_sample(building, config, base_weather, sample)
        for strategy in strategies:
            for severity in severities:
                current += 1
                if progress:
                    progress(current, total, f"sample {int(sample['sample_id'])} | {strategy} | {severity}")
                start = time.perf_counter()
                daily, _, summary = simulate_combo(
                    strategy=strategy,
                    severity=severity,
                    climate_name=climate,
                    bldg=bldg_s,
                    base_cfg=cfg_s,
                    base_weather=weather_s,
                    random_state=int(seed),
                    degradation_model="physics",
                )
                row = _summary_row(
                    summary,
                    daily,
                    run_type="robustness",
                    case_or_strategy=strategy,
                    severity=severity,
                    seed=int(seed),
                    sample_id=int(sample["sample_id"]),
                    runtime_seconds=time.perf_counter() - start,
                )
                for name in UNCERTAINTY_SPECS:
                    row[name] = float(sample[name])
                rows.append(row)
    return pd.DataFrame(rows)


def summarize_robustness(raw: pd.DataFrame) -> pd.DataFrame:
    metrics = ["energy_MWh", "mean_comfort_C", "maintenance_cost_USD", "mean_degradation", "total_cost_USD", "co2_tonne"]
    rows: List[Dict[str, object]] = []
    for (strategy, severity), group in raw.groupby(["case_or_strategy", "severity"]):
        for metric in metrics:
            x = pd.to_numeric(group[metric], errors="coerce").dropna().to_numpy(float)
            if not len(x):
                continue
            worst5_n = max(1, int(math.ceil(0.05 * len(x))))
            rows.append({
                "strategy": strategy,
                "severity": severity,
                "metric": metric,
                "mean": float(np.mean(x)),
                "median": float(np.median(x)),
                "std": float(np.std(x, ddof=1)) if len(x) > 1 else 0.0,
                "coefficient_of_variation": float(np.std(x, ddof=1) / np.mean(x)) if len(x) > 1 and abs(np.mean(x)) > 1e-12 else 0.0,
                "p05": float(np.quantile(x, 0.05)),
                "p95": float(np.quantile(x, 0.95)),
                "worst": float(np.max(x)),
                "worst_5pct_mean": float(np.mean(np.sort(x)[-worst5_n:])),
                "n": int(len(x)),
            })
    return pd.DataFrame(rows)


def probability_of_superiority(raw: pd.DataFrame, reference: str = "S3") -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    metrics = ["energy_MWh", "mean_comfort_C", "maintenance_cost_USD", "total_cost_USD", "mean_degradation"]
    for severity in sorted(raw["severity"].unique()):
        sev = raw[raw["severity"] == severity]
        ref = sev[sev["case_or_strategy"] == reference].set_index("sample_id")
        for benchmark in sorted(set(sev["case_or_strategy"]) - {reference}):
            other = sev[sev["case_or_strategy"] == benchmark].set_index("sample_id")
            common = ref.index.intersection(other.index)
            if not len(common):
                continue
            row: Dict[str, object] = {"severity": severity, "reference": reference, "benchmark": benchmark, "n_paired": int(len(common))}
            for metric in metrics:
                row[f"P_{reference}_better_{metric}"] = float(np.mean(ref.loc[common, metric].to_numpy(float) < other.loc[common, metric].to_numpy(float)))
            joint = (
                (ref.loc[common, "energy_MWh"].to_numpy(float) <= other.loc[common, "energy_MWh"].to_numpy(float))
                & (ref.loc[common, "mean_comfort_C"].to_numpy(float) <= other.loc[common, "mean_comfort_C"].to_numpy(float))
                & (ref.loc[common, "total_cost_USD"].to_numpy(float) <= other.loc[common, "total_cost_USD"].to_numpy(float))
            )
            strict = (
                (ref.loc[common, "energy_MWh"].to_numpy(float) < other.loc[common, "energy_MWh"].to_numpy(float))
                | (ref.loc[common, "mean_comfort_C"].to_numpy(float) < other.loc[common, "mean_comfort_C"].to_numpy(float))
                | (ref.loc[common, "total_cost_USD"].to_numpy(float) < other.loc[common, "total_cost_USD"].to_numpy(float))
            )
            row["joint_nondominance_probability"] = float(np.mean(joint & strict))
            rows.append(row)
    return pd.DataFrame(rows)


def paired_strategy_statistics(raw: pd.DataFrame, reference: str = "S3", n_boot: int = 1000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: List[Dict[str, object]] = []
    metrics = ["energy_MWh", "mean_comfort_C", "maintenance_cost_USD", "total_cost_USD", "mean_degradation"]
    for severity in sorted(raw["severity"].unique()):
        sev = raw[raw["severity"] == severity]
        ref = sev[sev["case_or_strategy"] == reference].set_index("sample_id")
        for benchmark in sorted(set(sev["case_or_strategy"]) - {reference}):
            other = sev[sev["case_or_strategy"] == benchmark].set_index("sample_id")
            common = ref.index.intersection(other.index)
            for metric in metrics:
                diff = ref.loc[common, metric].to_numpy(float) - other.loc[common, metric].to_numpy(float)
                if not len(diff):
                    continue
                boots = np.array([np.mean(rng.choice(diff, size=len(diff), replace=True)) for _ in range(n_boot)])
                try:
                    wilcoxon_p = float(stats.wilcoxon(diff, zero_method="wilcox", alternative="two-sided").pvalue)
                except ValueError:
                    wilcoxon_p = 1.0
                rows.append({
                    "severity": severity,
                    "reference": reference,
                    "benchmark": benchmark,
                    "metric": metric,
                    "n_paired": int(len(diff)),
                    "mean_difference_reference_minus_benchmark": float(np.mean(diff)),
                    "median_difference": float(np.median(diff)),
                    "bootstrap_CI95_low": float(np.quantile(boots, 0.025)),
                    "bootstrap_CI95_high": float(np.quantile(boots, 0.975)),
                    "wilcoxon_p_value": wilcoxon_p,
                    "rank_biserial_effect": float(np.mean(diff < 0) - np.mean(diff > 0)),
                })
    return pd.DataFrame(rows)


def sensitivity_problem(parameter_names: Sequence[str]) -> Dict[str, object]:
    names = list(parameter_names)
    return {
        "num_vars": len(names),
        "names": names,
        "bounds": [list(UNCERTAINTY_SPECS[name]) for name in names],
    }


def evaluate_sensitivity_matrix(
    matrix: np.ndarray,
    parameter_names: Sequence[str],
    building: BuildingSpec,
    config: HVACConfig,
    severity: str,
    target: str,
    climate: str = "C0_Baseline",
    seed: int = 42,
    progress: ProgressCallback = None,
) -> np.ndarray:
    base_weather = synthetic_weather_timeseries(config.TIME_STEP_HOURS, random_state=seed)
    values: List[float] = []
    total = len(matrix)
    for i, vector in enumerate(matrix, start=1):
        sample = pd.Series({name: 1.0 for name in UNCERTAINTY_SPECS})
        sample["temperature_bias_C"] = 0.0
        for name, value in zip(parameter_names, vector):
            sample[name] = float(value)
        bldg_s, cfg_s, weather_s = apply_uncertainty_sample(building, config, base_weather, sample)
        if progress:
            progress(i, total, f"sensitivity sample {i}/{total}")
        daily_s3, _, summary_s3 = simulate_combo(
            strategy="S3", severity=severity, climate_name=climate, bldg=bldg_s,
            base_cfg=cfg_s, base_weather=weather_s, random_state=seed, degradation_model="physics"
        )
        if target.startswith("S3_energy_saving_vs_"):
            benchmark = target.split("S3_energy_saving_vs_", 1)[1]
            _, _, summary_b = simulate_combo(
                strategy=benchmark, severity=severity, climate_name=climate, bldg=bldg_s,
                base_cfg=cfg_s, base_weather=weather_s, random_state=seed, degradation_model="physics"
            )
            # Positive values mean that S3 uses less energy than the benchmark.
            value = float(summary_b["Total Energy MWh"] - summary_s3["Total Energy MWh"])
        elif target == "S3_energy":
            value = float(summary_s3["Total Energy MWh"])
        elif target == "S3_comfort":
            value = float(summary_s3["Mean Comfort Deviation C"])
        elif target == "S3_maintenance_cost":
            value = float(pd.to_numeric(daily_s3["maintenance_cost_usd"], errors="coerce").fillna(0.0).sum())
        elif target == "S3_mean_degradation":
            value = float(summary_s3["Mean Degradation Index"])
        else:
            raise ValueError(f"Unsupported sensitivity target: {target}")
        values.append(value)
    return np.asarray(values, dtype=float)


def run_morris_analysis(
    building: BuildingSpec,
    config: HVACConfig,
    parameter_names: Sequence[str],
    severity: str,
    target: str,
    trajectories: int = 8,
    levels: int = 4,
    seed: int = 42,
    progress: ProgressCallback = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    from SALib.sample.morris import sample as morris_sample
    from SALib.analyze.morris import analyze as morris_analyze

    problem = sensitivity_problem(parameter_names)
    X = morris_sample(problem, N=int(trajectories), num_levels=int(levels), optimal_trajectories=None, seed=seed)
    Y = evaluate_sensitivity_matrix(X, parameter_names, building, config, severity, target, seed=seed, progress=progress)
    result = morris_analyze(problem, X, Y, num_levels=int(levels), print_to_console=False, seed=seed)
    indices = pd.DataFrame({
        "parameter": problem["names"],
        "mu": result["mu"],
        "mu_star": result["mu_star"],
        "sigma": result["sigma"],
        "mu_star_conf": result["mu_star_conf"],
    }).sort_values("mu_star", ascending=False)
    samples = pd.DataFrame(X, columns=problem["names"])
    samples[target] = Y
    return indices, samples


def run_sobol_analysis(
    building: BuildingSpec,
    config: HVACConfig,
    parameter_names: Sequence[str],
    severity: str,
    target: str,
    base_n: int = 64,
    seed: int = 42,
    progress: ProgressCallback = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    from SALib.sample.sobol import sample as sobol_sample
    from SALib.analyze.sobol import analyze as sobol_analyze

    problem = sensitivity_problem(parameter_names)
    X = sobol_sample(problem, int(base_n), calc_second_order=False, seed=seed)
    Y = evaluate_sensitivity_matrix(X, parameter_names, building, config, severity, target, seed=seed, progress=progress)
    result = sobol_analyze(problem, Y, calc_second_order=False, print_to_console=False)
    indices = pd.DataFrame({
        "parameter": problem["names"],
        "S1": result["S1"],
        "S1_conf": result["S1_conf"],
        "ST": result["ST"],
        "ST_conf": result["ST_conf"],
    }).sort_values("ST", ascending=False)
    samples = pd.DataFrame(X, columns=problem["names"])
    samples[target] = Y
    return indices, samples


def dataframe_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8-sig")


def results_zip(files: Dict[str, bytes | str]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, content in files.items():
            archive.writestr(name, content.encode("utf-8") if isinstance(content, str) else content)
    return buffer.getvalue()


def config_snapshot(building: BuildingSpec, config: HVACConfig) -> str:
    return json.dumps({"building": asdict(building), "hvac_config": asdict(config)}, indent=2, default=str)
