"""Convert a trusted historical training checkpoint into an inference state dictionary."""
import argparse
from pathlib import Path

from .common import read, require, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--artifact", choices=("detector", "dual_memory", "mlp", "mil_only_dual_memory"), required=True)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--trusted-source", action="store_true",
                        help="Allow legacy pickle loading for the SHA-256-matched local research artifact")
    args = parser.parse_args()
    require(args.input.resolve() != args.output.resolve(), "Choose a different output path")
    config = read(args.config)
    expected = config["checkpoint_sha256"][args.artifact]
    require(sha(args.input) == expected, "Input does not match the documented original checkpoint")
    import torch
    checkpoint = torch.load(args.input, map_location="cpu", weights_only=not args.trusted_source)
    state_key = config["detector_state_key"] if args.artifact == "detector" else config["adapter_state_key"]
    state = checkpoint[state_key] if state_key else checkpoint
    if args.artifact != "detector":
        require(checkpoint["step"] == config["adapter_steps"], "Expected the final adapter checkpoint")
        state = {key: value for key, value in state.items() if not key.startswith("head.")}
    require(bool(state) and all(isinstance(value, torch.Tensor) for value in state.values()),
            "Expected a tensor-only state dictionary")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        torch.save(state, stream)


if __name__ == "__main__":
    main()
