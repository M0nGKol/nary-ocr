from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

CONFIGS = str(Path(__file__).resolve().parents[1] / "configs")


@pytest.mark.parametrize("experiment", ["overfit50", "phase1a", "phase1b", "phase2", "bootstrap", "ablation_base",
                                        "ablation_a2_stride4", "ablation_a3_filter_all", "ablation_a4_decoder",
                                        "ablation_a5_plain", "ablation_a6_decoder_lm"])
@pytest.mark.parametrize("trainer", ["mac", "l4", "a100"])
def test_every_experiment_resolves(experiment, trainer):
    with initialize_config_dir(config_dir=CONFIGS, version_base="1.3"):
        cfg = compose("config", overrides=[f"experiment={experiment}", f"trainer={trainer}"])
    assert cfg.model.in_channels == 1 and cfg.trainer.name == trainer


def test_phase2_shares_sum_to_one():
    with initialize_config_dir(config_dir=CONFIGS, version_base="1.3"):
        cfg = compose("config", overrides=["experiment=phase2"])
    assert sum(s.share for s in cfg.data.slices.values()) == pytest.approx(1.0)
    assert cfg.optim.lr == pytest.approx(3e-5)
