"""Ensure ablations evaluate their own resolved configuration and artifacts."""

from scripts.run_campaign import campaign_runs


def test_campaign_matrix_is_unique_and_uses_resolved_ablation_configs():
    runs = list(campaign_runs("config/campaign_detectionv3_fp32.yaml", "FakeAV", "cuda"))
    assert len(runs) == 15
    assert len({run["checkpoint"] for run in runs}) == 15
    assert {run["seed"] for run in runs} == {42, 52, 62}
    for run in runs:
        assert run["resolved_config"] in run["evaluate"]
        assert run["checkpoint"] in run["evaluate"]
        if run["ablation"] != "full":
            assert run["ablation"] in run["campaign_name"]
