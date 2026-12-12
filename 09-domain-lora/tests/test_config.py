from pathlib import Path

import pytest

from sdlora.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def test_shipped_configs_load():
    main = load_config(ROOT / "configs/main.yaml")
    assert main.seeds == [0, 1, 2]
    assert main.variants() == ["base", "lora_r16@400", "lora_r16@800", "lora_r16@1600"]
    # The variant names must follow the config, so a rank change cannot leave
    # stale r8 labels in the reports.
    assert main.variants()[1:] == [f"lora_r{main.train.rank}@{s}" for s in main.train.checkpoints]
    smoke = load_config(ROOT / "configs/smoke.yaml")
    assert smoke.train.checkpoints[-1] == smoke.train.steps


def test_overrides_and_validation():
    c = load_config(None, ["train.rank=16", "train.steps=200", "train.checkpoints=[100,200]"])
    assert c.train.rank == 16 and c.variants()[-1] == "lora_r16@200"
    for bad in (["train.checkpoints=[400,300]"], ["data.resolution=500"], ["model.dtype=bf16"],
                ["safety.clip_threshold=1.5"], ["seeds=[0,0]"], ["nokeyvalue"]):
        with pytest.raises(ValueError):
            load_config(None, bad)
