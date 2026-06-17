from analysis_core import default_building, default_config, run_ablation


if __name__ == "__main__":
    cfg = default_config(years=1, apo_pop=4, apo_iters=1)
    result = run_ablation(
        default_building(),
        cfg,
        cases=["A0_Full_S3", "A1_No_online_optimization"],
        severities=["Moderate"],
        seeds=[1],
    )
    assert len(result) == 2
    assert result["state_update_audit_passed"].all()
    print(result[["case_or_strategy", "energy_MWh", "mean_comfort_C", "state_update_audit_passed"]].to_string(index=False))
