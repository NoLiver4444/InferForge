
from pathlib import Path
import json

import torch


ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent

SOURCE = ROOT / "artifacts" / "mnist_mlp.pth"
DESTINATION = PROJECT_ROOT / "models" / "mnist_mlp.json"


def export_linear(state_dict, prefix, in_features, out_features):
    weight = state_dict[f"{prefix}.weight"]
    bias = state_dict[f"{prefix}.bias"]

    assert tuple(weight.shape) == (out_features, in_features)
    assert tuple(bias.shape) == (out_features,)

    # PyTorch: [out_features, in_features]
    # InferForge: [in_features, out_features]
    weight = weight.detach().cpu().t().contiguous()
    bias = bias.detach().cpu()

    return {
        "type": "linear",
        "in_features": in_features,
        "out_features": out_features,
        "weights": weight.tolist(),
        "bias": bias.tolist()
    }


def main():
    if not SOURCE.is_file():
        raise FileNotFoundError(
            f"Model weights not found: {SOURCE}"
        )

    state_dict = torch.load(
        SOURCE,
        map_location="cpu",
        weights_only=True
    )

    # nn.Sequential:
    # network.0 = Flatten
    # network.1 = Linear(784, 128)
    # network.2 = ReLU
    # network.3 = Linear(128, 10)

    model_json = {
        "model_id": "mnist_mlp",
        "layers": [
            export_linear(
                state_dict,
                "network.1",
                784,
                128
            ),
            {
                "type": "relu"
            },
            export_linear(
                state_dict,
                "network.3",
                128,
                10
            )
        ]
    }

    assert len(model_json["layers"]) == 3

    parameter_count = (
        784 * 128 + 128
        + 128 * 10 + 10
    )

    DESTINATION.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with DESTINATION.open("w", encoding="utf-8") as file:
        json.dump(
            model_json,
            file,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False
        )

    print("Export successful!")
    print("Model:", model_json["model_id"])
    print("Layers:", len(model_json["layers"]))
    print("Parameters:", parameter_count)
    print("Saved to:", DESTINATION)
    print(
        "File size:",
        round(DESTINATION.stat().st_size / 1024, 2),
        "KiB"
    )


if __name__ == "__main__":
    main()
