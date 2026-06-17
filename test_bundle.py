from analysis_core import (
    ABLATION_CASES,
    configure_ablation_case,
    default_config,
    generate_lhs_samples,
)


def test_all_ablation_cases_are_configurable():
    base = default_config(years=1, apo_pop=4, apo_iters=1)
    for name in ABLATION_CASES:
        cfg = configure_ablation_case(base, name)
        assert cfg.ABLATION_MAINTENANCE_MODE


def test_energy_only_weights():
    cfg = configure_ablation_case(default_config(), "A7_Energy_only")
    assert cfg.W_ENERGY == 1.0
    assert cfg.W_DEGRAD == 0.0
    assert cfg.W_COMFORT == 0.0
    assert cfg.W_CARBON == 0.0


def test_lhs_samples_are_within_bounds():
    samples = generate_lhs_samples(8, seed=5)
    assert len(samples) == 8
    assert samples["occupancy_multiplier"].between(0.8, 1.2).all()
    assert samples["temperature_bias_C"].between(-2.0, 2.0).all()
