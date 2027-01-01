"""Run in the pinned OpenPI environment. Bind only to the local loopback."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = "myg2007/pi05-lekiwi-stacking-30eps-4999"
REV = "8faf621525f680d50cdca9f2fe984dfe44fe89b1"
CONFIG = "pi05_lekiwi_stacking_lora"


def verify(root):
    manifest = json.loads((HERE / "baseline.sha256.json").read_text())
    for name, expected in manifest.items():
        digest = hashlib.sha256()
        with (root / name).open("rb") as stream:
            for block in iter(lambda: stream.read(8 << 20), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"Checkpoint digest mismatch: {name}")
    print("Verified", len(manifest), "checkpoint files", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--smoke", type=Path)
    args = parser.parse_args()
    if args.checkpoint:
        root = args.checkpoint.resolve()
    else:
        from huggingface_hub import snapshot_download
        root = Path(snapshot_download(REPO, revision=REV, allow_patterns=["params/**", "assets/**"]))
    verify(root)
    import jax
    from openpi.policies import policy_config
    from openpi.training import config
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer

    print(jax.devices(), flush=True)
    if not args.smoke and jax.default_backend() != "gpu":
        raise RuntimeError("Expected a CUDA JAX runtime")
    policy = policy_config.create_trained_policy(config.get_config(CONFIG), root)
    if args.smoke:
        with np.load(args.smoke) as samples:
            for i in (0, 5, 10):
                obs = {k: samples[k][i] for k in ("front", "wrist", "state")}
                obs["prompt"] = str(samples["prompt"])
                out = policy.infer(obs)
                actions = out["actions"]
                if actions.shape != (15, 9) or not np.isfinite(actions).all() or actions[:, 6:].any():
                    raise ValueError("Invalid arm or base output")
                print(i, actions.shape, np.mean(abs(actions[:, :6] - samples["action"][i, :, :6])), flush=True)
        return
    print("Policy loaded. Serving on 127.0.0.1:8000", flush=True)
    WebsocketPolicyServer(policy, host="127.0.0.1", port=8000,
                          metadata={"revision": REV, "config": CONFIG}).serve_forever()


if __name__ == "__main__":
    main()
