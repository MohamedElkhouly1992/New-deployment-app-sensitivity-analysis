from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from analysis_core import (
    ABLATION_CASES,
    SEVERITIES,
    STRATEGIES,
    UNCERTAINTY_SPECS,
    config_snapshot,
    dataframe_csv_bytes,
    default_building,
    default_config,
    generate_lhs_samples,
    paired_strategy_statistics,
    probability_of_superiority,
    results_zip,
    run_ablation,
    run_morris_analysis,
    run_robustness,
    run_sobol_analysis,
    run_strategy_benchmarks,
    summarize_ablation,
    summarize_robustness,
)

st.set_page_config(page_title="S3 Ablation, Robustness & Sensitivity", layout="wide")

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.2rem; padding-bottom: 2rem;}
    .small-note {font-size: 0.9rem; color: #4a5568;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("S3 Ablation, Robustness and Sensitivity Analysis")
st.caption("Corrected one-state-update HVAC reduced-order solver | Streamlit research deployment")

with st.sidebar:
    st.header("Frozen model setup")
    years = st.number_input("Simulation years", min_value=1, max_value=5, value=1, step=1)
    apo_pop = st.number_input("Inner S3 population", min_value=4, max_value=30, value=6, step=1)
    apo_iters = st.number_input("Inner S3 iterations", min_value=1, max_value=20, value=3, step=1)
    time_step = st.selectbox("Time step", [24.0, 12.0, 6.0], index=0, format_func=lambda x: f"{x:g} h")
    seed_default = st.number_input("Base random seed", min_value=1, max_value=999999, value=42, step=1)

    st.divider()
    st.subheader("Building")
    area = st.number_input("Conditioned area (m²)", min_value=100.0, value=17984.4, step=100.0)
    spaces = st.number_input("Number of zones/spaces", min_value=1, value=310, step=1)
    occ_density = st.number_input("Occupancy density (persons/m²)", min_value=0.001, value=0.11, step=0.01, format="%.3f")
    lighting = st.number_input("Lighting load (W/m²)", min_value=0.0, value=10.0, step=0.5)
    equipment = st.number_input("Equipment load (W/m²)", min_value=0.0, value=8.0, step=0.5)
    infiltration = st.number_input("Infiltration (ACH)", min_value=0.0, value=0.5, step=0.1)

    st.divider()
    st.subheader("HVAC")
    cop_cool = st.number_input("Nominal cooling COP", min_value=1.0, value=4.5, step=0.1)
    cop_heat = st.number_input("Nominal heating COP", min_value=1.0, value=3.2, step=0.1)
    t_set = st.number_input("Nominal setpoint (°C)", min_value=18.0, max_value=28.0, value=23.0, step=0.5)
    e_price = st.number_input("Electricity tariff (USD/kWh)", min_value=0.0, value=0.12, step=0.01)

building = default_building()
building.conditioned_area_m2 = float(area)
building.n_spaces = int(spaces)
building.occupancy_density_p_m2 = float(occ_density)
building.lighting_w_m2 = float(lighting)
building.equipment_w_m2 = float(equipment)
building.infiltration_ach = float(infiltration)

config = default_config(years=int(years), apo_pop=int(apo_pop), apo_iters=int(apo_iters))
config.TIME_STEP_HOURS = float(time_step)
config.COP_COOL_NOM = float(cop_cool)
config.COP_HEAT_NOM = float(cop_heat)
config.T_SET = float(t_set)
config.ABLATION_FIXED_SETPOINT_C = float(t_set)
config.E_PRICE = float(e_price)

st.warning(
    "Full five-year robustness and Sobol experiments can require thousands of solver runs. "
    "Use the pilot settings in Streamlit Cloud, then run the final design locally or on a research workstation."
)

intro, ablation_tab, robustness_tab, sensitivity_tab, methods_tab = st.tabs(
    ["Overview", "Ablation", "Robustness", "Sensitivity", "Methods & deployment"]
)

with intro:
    st.subheader("What this application tests")
    c1, c2, c3 = st.columns(3)
    c1.metric("Ablation variants", len(ABLATION_CASES))
    c2.metric("Benchmark strategies", len(STRATEGIES))
    c3.metric("Uncertain inputs", len(UNCERTAINTY_SPECS))

    st.markdown(
        """
        **Ablation** identifies which S3 components produce the observed performance.
        **Robustness** evaluates whether S3 remains competitive when building, degradation, weather and tariff inputs vary.
        **Sensitivity** ranks the uncertain inputs that control S3 performance or its energy advantage over S0–S2.
        """
    )
    st.dataframe(
        pd.DataFrame(
            [{"case": name, "description": spec["description"]} for name, spec in ABLATION_CASES.items()]
        ),
        use_container_width=True,
        hide_index=True,
    )
    st.download_button(
        "Download frozen configuration JSON",
        data=config_snapshot(building, config),
        file_name="frozen_config.json",
        mime="application/json",
    )

with ablation_tab:
    st.subheader("S3 component ablation")
    case_names = st.multiselect("Ablation variants", list(ABLATION_CASES), default=list(ABLATION_CASES))
    ab_severities = st.multiselect("Degradation severities", list(SEVERITIES), default=["Moderate", "High"])
    seed_text = st.text_input("Optimizer seeds (comma separated)", value="1,11,21")
    include_benchmarks = st.checkbox("Also run S0–S3 benchmarks", value=True)
    benchmark_strategies = st.multiselect("Benchmark strategies", list(STRATEGIES), default=list(STRATEGIES), disabled=not include_benchmarks)

    try:
        ab_seeds = [int(x.strip()) for x in seed_text.split(",") if x.strip()]
    except ValueError:
        ab_seeds = []
        st.error("Seeds must be comma-separated integers.")

    estimated_runs = len(case_names) * len(ab_severities) * len(ab_seeds)
    if include_benchmarks:
        estimated_runs += len(benchmark_strategies) * len(ab_severities) * len(ab_seeds)
    st.info(f"Planned solver runs: {estimated_runs}")

    if st.button("Run ablation analysis", type="primary", disabled=not (case_names and ab_severities and ab_seeds)):
        progress_bar = st.progress(0.0)
        status = st.empty()

        def update_progress(i: int, total: int, label: str) -> None:
            progress_bar.progress(min(i / max(total, 1), 1.0))
            status.write(label)

        try:
            raw = run_ablation(building, config, case_names, ab_severities, ab_seeds, progress=update_progress)
            summary = summarize_ablation(raw)
            bench = pd.DataFrame()
            if include_benchmarks:
                progress_bar.progress(0.0)
                bench = run_strategy_benchmarks(building, config, benchmark_strategies, ab_severities, ab_seeds, progress=update_progress)
            st.session_state["ablation_raw"] = raw
            st.session_state["ablation_summary"] = summary
            st.session_state["benchmark_raw"] = bench
            progress_bar.progress(1.0)
            status.success("Ablation analysis completed.")
        except Exception as exc:
            st.exception(exc)

    if "ablation_summary" in st.session_state:
        raw = st.session_state["ablation_raw"]
        summary = st.session_state["ablation_summary"]
        st.subheader("Ablation summary")
        st.dataframe(summary, use_container_width=True, hide_index=True)

        metric = st.selectbox(
            "Plot metric",
            ["energy_MWh", "mean_comfort_C", "maintenance_cost_USD", "mean_degradation", "total_cost_USD"],
            key="ablation_metric",
        )
        plot_df = raw.groupby(["case_or_strategy", "severity"], as_index=False)[metric].mean()
        fig, ax = plt.subplots(figsize=(10, 5.5))
        for severity, group in plot_df.groupby("severity"):
            ax.plot(group["case_or_strategy"], group[metric], marker="o", label=severity)
        ax.set_ylabel(metric)
        ax.set_xlabel("Ablation variant")
        ax.tick_params(axis="x", rotation=45)
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        st.pyplot(fig)

        failed = raw[~raw["state_update_audit_passed"]]
        if failed.empty:
            st.success("All ablation rows passed the corrected one-state-update audit.")
        else:
            st.error(f"{len(failed)} ablation runs failed the state-update audit.")
            st.dataframe(failed)

        files = {
            "ablation_raw.csv": dataframe_csv_bytes(raw),
            "ablation_summary.csv": dataframe_csv_bytes(summary),
            "frozen_config.json": config_snapshot(building, config),
        }
        if "benchmark_raw" in st.session_state and not st.session_state["benchmark_raw"].empty:
            files["benchmark_raw.csv"] = dataframe_csv_bytes(st.session_state["benchmark_raw"])
        st.download_button(
            "Download ablation result package",
            data=results_zip(files),
            file_name="s3_ablation_results.zip",
            mime="application/zip",
        )

with robustness_tab:
    st.subheader("Paired uncertainty and robustness analysis")
    n_samples = st.number_input("Latin-hypercube samples", min_value=4, max_value=300, value=12, step=4)
    rb_strategies = st.multiselect("Strategies", list(STRATEGIES), default=list(STRATEGIES), key="rob_strats")
    rb_severities = st.multiselect("Severities", list(SEVERITIES), default=["Moderate", "High"], key="rob_sev")
    rb_seed = st.number_input("Sampling seed", min_value=1, value=int(seed_default), step=1, key="rob_seed")
    planned = int(n_samples) * len(rb_strategies) * len(rb_severities)
    st.info(f"Planned solver runs: {planned}. The same uncertainty sample is applied to every selected strategy.")

    with st.expander("Uncertainty ranges"):
        st.dataframe(
            pd.DataFrame(
                [{"parameter": n, "lower": b[0], "upper": b[1]} for n, b in UNCERTAINTY_SPECS.items()]
            ),
            use_container_width=True,
            hide_index=True,
        )

    if st.button("Run robustness analysis", type="primary", disabled=not (rb_strategies and rb_severities)):
        progress_bar = st.progress(0.0)
        status = st.empty()

        def update_rob(i: int, total: int, label: str) -> None:
            progress_bar.progress(min(i / max(total, 1), 1.0))
            status.write(label)

        try:
            samples = generate_lhs_samples(int(n_samples), int(rb_seed))
            raw = run_robustness(building, config, samples, rb_strategies, rb_severities, seed=int(rb_seed), progress=update_rob)
            summary = summarize_robustness(raw)
            probability = probability_of_superiority(raw, reference="S3") if "S3" in rb_strategies else pd.DataFrame()
            stats_df = paired_strategy_statistics(raw, reference="S3", n_boot=500, seed=int(rb_seed)) if "S3" in rb_strategies else pd.DataFrame()
            st.session_state["robustness_samples"] = samples
            st.session_state["robustness_raw"] = raw
            st.session_state["robustness_summary"] = summary
            st.session_state["robustness_probability"] = probability
            st.session_state["robustness_stats"] = stats_df
            progress_bar.progress(1.0)
            status.success("Robustness analysis completed.")
        except Exception as exc:
            st.exception(exc)

    if "robustness_summary" in st.session_state:
        samples = st.session_state["robustness_samples"]
        raw = st.session_state["robustness_raw"]
        summary = st.session_state["robustness_summary"]
        probability = st.session_state["robustness_probability"]
        stats_df = st.session_state["robustness_stats"]

        st.subheader("Robustness statistics")
        st.dataframe(summary, use_container_width=True, hide_index=True)
        if not probability.empty:
            st.subheader("Probability that S3 outperforms each benchmark")
            st.dataframe(probability, use_container_width=True, hide_index=True)
        if not stats_df.empty:
            st.subheader("Paired bootstrap and Wilcoxon comparisons")
            st.dataframe(stats_df, use_container_width=True, hide_index=True)

        chart_metric = st.selectbox(
            "Distribution metric",
            ["energy_MWh", "mean_comfort_C", "maintenance_cost_USD", "total_cost_USD", "mean_degradation"],
            key="robust_metric",
        )
        fig, ax = plt.subplots(figsize=(9, 5.5))
        labels, data = [], []
        for (strategy, severity), group in raw.groupby(["case_or_strategy", "severity"]):
            labels.append(f"{strategy}-{severity}")
            data.append(group[chart_metric].to_numpy(float))
        ax.boxplot(data, tick_labels=labels, showfliers=False)
        ax.set_ylabel(chart_metric)
        ax.tick_params(axis="x", rotation=45)
        ax.grid(alpha=0.25)
        fig.tight_layout()
        st.pyplot(fig)

        files = {
            "robustness_samples.csv": dataframe_csv_bytes(samples),
            "robustness_raw.csv": dataframe_csv_bytes(raw),
            "robustness_summary.csv": dataframe_csv_bytes(summary),
            "probability_of_superiority.csv": dataframe_csv_bytes(probability),
            "paired_statistics.csv": dataframe_csv_bytes(stats_df),
            "frozen_config.json": config_snapshot(building, config),
        }
        st.download_button(
            "Download robustness result package",
            data=results_zip(files),
            file_name="s3_robustness_results.zip",
            mime="application/zip",
        )

with sensitivity_tab:
    st.subheader("Global sensitivity analysis")
    sensitivity_method = st.radio("Method", ["Morris screening", "Sobol indices"], horizontal=True)
    parameter_names = st.multiselect(
        "Uncertain parameters",
        list(UNCERTAINTY_SPECS),
        default=list(UNCERTAINTY_SPECS)[:6] if sensitivity_method == "Sobol indices" else list(UNCERTAINTY_SPECS),
    )
    sn_severity = st.selectbox("Severity", list(SEVERITIES), index=1)
    target_options = {
        "S3 total energy": "S3_energy",
        "S3 comfort deviation": "S3_comfort",
        "S3 direct maintenance cost": "S3_maintenance_cost",
        "S3 mean degradation": "S3_mean_degradation",
        "S3 energy saving versus S0": "S3_energy_saving_vs_S0",
        "S3 energy saving versus S1": "S3_energy_saving_vs_S1",
        "S3 energy saving versus S2": "S3_energy_saving_vs_S2",
    }
    target_label = st.selectbox("Sensitivity output", list(target_options))
    target = target_options[target_label]
    sens_seed = st.number_input("Sensitivity seed", min_value=1, value=int(seed_default), step=1, key="sens_seed")

    if sensitivity_method == "Morris screening":
        trajectories = st.number_input("Morris trajectories", min_value=4, max_value=30, value=6, step=1)
        levels = st.selectbox("Morris levels", [4, 6, 8], index=0)
        evaluations = int(trajectories) * (len(parameter_names) + 1)
    else:
        base_n = st.selectbox("Sobol base sample N", [8, 16, 32, 64, 128], index=1)
        evaluations = int(base_n) * (len(parameter_names) + 2)
    if target.startswith("S3_energy_saving_vs_"):
        evaluations *= 2
    st.info(f"Approximate solver runs: {evaluations}")

    if st.button("Run sensitivity analysis", type="primary", disabled=not parameter_names):
        progress_bar = st.progress(0.0)
        status = st.empty()

        def update_sens(i: int, total: int, label: str) -> None:
            progress_bar.progress(min(i / max(total, 1), 1.0))
            status.write(label)

        try:
            if sensitivity_method == "Morris screening":
                indices, samples = run_morris_analysis(
                    building, config, parameter_names, sn_severity, target,
                    trajectories=int(trajectories), levels=int(levels), seed=int(sens_seed), progress=update_sens,
                )
                method_key = "morris"
            else:
                indices, samples = run_sobol_analysis(
                    building, config, parameter_names, sn_severity, target,
                    base_n=int(base_n), seed=int(sens_seed), progress=update_sens,
                )
                method_key = "sobol"
            st.session_state["sensitivity_indices"] = indices
            st.session_state["sensitivity_samples"] = samples
            st.session_state["sensitivity_method"] = method_key
            st.session_state["sensitivity_target"] = target
            progress_bar.progress(1.0)
            status.success("Sensitivity analysis completed.")
        except Exception as exc:
            st.exception(exc)

    if "sensitivity_indices" in st.session_state:
        indices = st.session_state["sensitivity_indices"]
        samples = st.session_state["sensitivity_samples"]
        method_key = st.session_state["sensitivity_method"]
        st.dataframe(indices, use_container_width=True, hide_index=True)

        fig, ax = plt.subplots(figsize=(9, 5.5))
        if method_key == "morris":
            ax.scatter(indices["mu_star"], indices["sigma"])
            for _, row in indices.iterrows():
                ax.annotate(row["parameter"], (row["mu_star"], row["sigma"]), fontsize=8)
            ax.set_xlabel("Morris μ*")
            ax.set_ylabel("Morris σ")
        else:
            x = np.arange(len(indices))
            width = 0.38
            ax.bar(x - width / 2, indices["S1"], width, label="S1")
            ax.bar(x + width / 2, indices["ST"], width, label="ST")
            ax.set_xticks(x, indices["parameter"], rotation=45, ha="right")
            ax.set_ylabel("Sobol sensitivity index")
            ax.legend()
        ax.grid(alpha=0.25)
        fig.tight_layout()
        st.pyplot(fig)

        files = {
            f"{method_key}_indices.csv": dataframe_csv_bytes(indices),
            f"{method_key}_samples_and_output.csv": dataframe_csv_bytes(samples),
            "frozen_config.json": config_snapshot(building, config),
        }
        st.download_button(
            "Download sensitivity result package",
            data=results_zip(files),
            file_name=f"s3_{method_key}_sensitivity_results.zip",
            mime="application/zip",
        )

with methods_tab:
    st.subheader("Recommended execution sequence")
    st.markdown(
        """
        1. Run the ablation pilot with one year, Moderate/High severity and three seeds.
        2. Confirm that all variants produce logically different outputs and pass the state-update audit.
        3. Run a small paired robustness pilot with 12–20 Latin-hypercube samples.
        4. Run Morris screening and select the six most influential inputs.
        5. Run Sobol only on those six inputs.
        6. Run the full five-year design locally after the pilot workflow is stable.
        """
    )
    st.subheader("Scientific limitations")
    st.markdown(
        """
        - This application performs solver-based analysis; it does not rely on the earlier surrogate-only NSGA-II output.
        - Streamlit Cloud is appropriate for pilot designs, not thousands of five-year simulations.
        - The uncertainty ranges are research assumptions and must be justified in the manuscript.
        - A statistical result is only credible when the same uncertainty sample is applied to all compared strategies.
        - Final manuscript numbers must come from the corrected solver and the exported configuration snapshot.
        """
    )
    st.code("streamlit run streamlit_app.py", language="bash")
