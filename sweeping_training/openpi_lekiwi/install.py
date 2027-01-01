"""Register the LeKiwi policy on the pinned OpenPI checkout, preserving other edits."""

import argparse
from pathlib import Path
import subprocess

COMMIT = "215abfb217dbac7d5f1273282331b9b1866c0479"
HERE = Path(__file__).resolve().parent

CONFIG = '''_LEKIWI_SWEEPING_MODEL = pi0_config.Pi0Config(
    pi05=True,
    action_dim=32,
    action_horizon=15,
    discrete_state_input=True,
    paligemma_variant="gemma_2b_lora",
    action_expert_variant="gemma_300m_lora",
)

_CONFIGS = [
    TrainConfig(
        name="pi05_lekiwi_sweeping_lora",
        model=_LEKIWI_SWEEPING_MODEL,
        data=SimpleDataConfig(
            repo_id=LEKIWI_REPO_ID,
            base_config=DataConfig(
                prompt_from_task=True,
                action_sequence_keys=("action",),
                repack_transforms=_transforms.Group(
                    inputs=[
                        _transforms.RepackTransform(
                            {
                                "front": "observation.images.front",
                                "wrist": "observation.images.wrist",
                                "state": "observation.state",
                                "actions": "action",
                                "prompt": "prompt",
                            }
                        )
                    ]
                ),
            ),
            data_transforms=lekiwi_sweeping_policy.LeKiwiTransforms(),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        freeze_filter=_LEKIWI_SWEEPING_MODEL.get_freeze_filter(),
        ema_decay=None,
        batch_size=16,
        num_workers=2,
        num_train_steps=10_000,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=200,
            peak_lr=2.5e-5,
            decay_steps=10_000,
            decay_lr=2.5e-6,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        log_interval=10,
        save_interval=1_000,
        keep_period=1_000,
        wandb_enabled=False,
    ),
'''


def insert_once(source, anchor, replacement):
    if replacement in source:
        return source
    if source.count(anchor) != 1:
        raise SystemExit(f"Expected a single occurrence of {anchor!r}. Check local edits.")
    return source.replace(anchor, replacement, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path, help="Path to the OpenPI Git checkout")
    parser.add_argument("--repo-id", required=True, help="Hugging Face dataset owner/name")
    args = parser.parse_args()
    root = args.checkout.expanduser().resolve()
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    if head != COMMIT:
        raise SystemExit(f"Expected OpenPI {COMMIT}, found {head}")
    package = root / "src/openpi"
    policy = package / "policies/lekiwi_sweeping_policy.py"
    config = package / "training/config.py"
    loader = package / "training/data_loader.py"
    policy_text = (HERE / "lekiwi_policy.py").read_text()
    if policy.exists() and policy.read_text() != policy_text:
        raise SystemExit(f"Refusing to overwrite a different adapter at {policy}")

    source = config.read_text()
    model, entry = CONFIG.replace("LEKIWI_REPO_ID", repr(args.repo_id)).split("_CONFIGS = [\n")
    full_model = model.replace("_LEKIWI_SWEEPING_MODEL", "_LEKIWI_SWEEPING_FULL").replace('_lora"', '"')
    full_entry = (entry.replace("_LEKIWI_SWEEPING_MODEL", "_LEKIWI_SWEEPING_FULL")
                  .replace("sweeping_lora", "sweeping_full")
                  .replace("peak_lr=2.5e-5", "peak_lr=5e-6")
                  .replace("decay_lr=2.5e-6", "decay_lr=5e-7"))
    entry = model + full_model + "_CONFIGS = [\n" + entry + full_entry
    if "pi05_lekiwi_sweeping_" in source and entry not in source:
        raise SystemExit("A different LeKiwi sweeping config is already registered. Inspect config.py first.")
    anchor = "import openpi.policies.libero_policy as libero_policy"
    source = insert_once(source, anchor, "import openpi.policies.lekiwi_sweeping_policy as lekiwi_sweeping_policy\n" + anchor)
    source = insert_once(source, "_CONFIGS = [\n", entry)

    # Preserve the existing Torch PyAV patch. Apply it on a fresh checkout as well.
    loader_text = loader.read_text()
    anchor = "    dataset = lerobot_dataset.LeRobotDataset(\n        data_config.repo_id,\n"
    if "video_backend=" not in loader_text:
        loader_text = insert_once(loader_text, anchor, anchor + '        video_backend=os.getenv("OPENPI_VIDEO_BACKEND"),\n')
    if "import os" not in loader_text.splitlines():
        loader_text = insert_once(loader_text, "import logging\n", "import logging\nimport os\n")

    files = {policy: policy_text, config: source, loader: loader_text}
    for path, content in files.items():
        compile(content, str(path), "exec")
    for path, content in files.items():
        if not path.exists() or path.read_text() != content:
            path.write_text(content)
            print("Updated", path)
    print("Registered sweeping LoRA and full configs for", args.repo_id)


if __name__ == "__main__":
    main()
