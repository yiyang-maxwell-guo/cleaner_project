"""CPU integration check using the actual OpenPI loader, model transforms and merged data."""

import argparse

import numpy as np

from openpi import transforms
from openpi.training import config, data_loader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-stats", action="store_true")
    args = parser.parse_args()
    cfg = config.get_config("pi05_lekiwi_stacking_lora")
    data = cfg.data.create(cfg.assets_dirs, cfg.model)
    print("Dataset:", data.repo_id)
    print("Assets:", cfg.assets_dirs / data.repo_id)
    if args.require_stats and data.norm_stats is None:
        raise FileNotFoundError("Run scripts/compute_norm_stats.py for this configuration first.")
    if data.norm_stats is not None:
        for name in ("state", "actions"):
            stats = data.norm_stats[name]
            assert stats.mean.shape == (6,)
            assert np.isfinite(stats.mean).all() and np.isfinite(stats.std).all()
            assert np.all(stats.q99 > stats.q01), f"Constant or invalid {name} dimension"

    raw = data_loader.create_torch_dataset(data, cfg.model.action_horizon, cfg.model)
    assert len(raw) == 16403, "Expected the 30-episode merged stacking dataset"
    processed = data_loader.transform_dataset(raw, data, skip_norm_stats=data.norm_stats is None)
    # Check both sides of the original 10/8/12 session boundaries.
    for index in (0, 5770, 5771, 10264, 10265, 16402):
        item = raw[index]
        for fn in (*data.repack_transforms.inputs, *data.data_transforms.inputs):
            item = fn(item)
        assert str(item["prompt"]).strip()
        assert item["state"].shape == (6,) and item["actions"].shape == (15, 6)
        assert item["image_mask"] == {"base_0_rgb": True, "left_wrist_0_rgb": True, "right_wrist_0_rgb": False}

        sample = processed[index]
        assert sample["state"].shape == (32,) and sample["actions"].shape == (15, 32)
        assert np.isfinite(sample["actions"]).all() and np.isfinite(sample["state"]).all()
        assert sample["tokenized_prompt_mask"].any()
        for image in sample["image"].values():
            assert image.shape == (224, 224, 3)

        # Put nonzero values into all padding slots to catch any leakage into the base.
        predictions = sample["actions"].copy()
        predictions[:, 6:] = 42
        out = {"actions": predictions, "state": sample["state"]}
        if data.norm_stats is not None:
            out = transforms.Unnormalize(data.norm_stats, use_quantiles=data.use_quantile_norm)(out)
        for fn in data.data_transforms.outputs:
            out = fn(out)
        assert out["actions"].shape == (15, 9)
        np.testing.assert_allclose(out["actions"][:, :6], item["actions"], atol=1e-4)
        assert np.all(out["actions"][:, 6:] == 0)

    print("PASS: LeKiwi images, prompt, 6D targets, 32D padding and stationary 9D output.")
    print("Normalization:", "verified" if data.norm_stats is not None else "pending")


if __name__ == "__main__":
    main()
