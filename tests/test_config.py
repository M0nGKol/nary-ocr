from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

CONFIGS = str(Path(__file__).resolve().parents[1] / "configs")


@pytest.mark.parametrize("experiment", ["overfit50", "phase1a", "phase1b", "phase2", "bootstrap", "ablation_base",
                                        "ablation_a2_stride4", "ablation_a3_filter_all", "ablation_a4_decoder",
                                        "ablation_a5_plain", "ablation_a6_decoder_lm", "phase2_aug",
                                        "phase2_aug_math"])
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


def test_retrain_experiments_change_only_what_they_say():
    with initialize_config_dir(config_dir=CONFIGS, version_base="1.3"):
        base = compose("config", overrides=["experiment=phase2"])
        aug = compose("config", overrides=["experiment=phase2_aug"])
        math = compose("config", overrides=["experiment=phase2_aug_math"])
    from omegaconf import OmegaConf
    assert (aug.data.augment.box_jitter, aug.data.augment.scan) == (0.5, 0.25)
    assert base.data.augment.get("box_jitter") is None  # phase2 itself is unchanged
    for c in (aug, math):  # same schedule, LR, start and validation as phase2
        assert c.schedule == base.schedule and c.optim.lr == base.optim.lr
        assert OmegaConf.to_container(c.data.validation) == OmegaConf.to_container(base.data.validation)
        assert c.init_from == base.init_from and c.data.augment.strength == "full"
        assert c.data.augment.handwriting.elastic == base.data.augment.handwriting.elastic
    assert dict(math.data.slices.printed.sources) == {"text_book": 17302, "math_textbook_v2": 18000}
    assert math.data.slices.printed.share == base.data.slices.printed.share
    assert dict(aug.data.slices.printed.sources) == dict(base.data.slices.printed.sources)
    assert sum(s.share for s in math.data.slices.values()) == pytest.approx(1.0)
