
from pathlib import Path
from urllib.request import Request, urlopen
import json

import torch
from torch import nn
from torchvision import datasets, transforms


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "artifacts" / "mnist_mlp.pth"
DATA_PATH = ROOT / "data"

URL = "http://127.0.0.1:8080/predict"

SAMPLES = 200
TOLERANCE = 1e-3


class MNISTClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.network(x)


def predict_cpp(image):
    payload = json.dumps({
        "model_id": "mnist_mlp",
        "input": image.flatten().tolist()
    }).encode("utf-8")

    request = Request(
        URL,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    with urlopen(request, timeout=15) as response:
        result = json.load(response)

    output = result["output"]

    if len(output) != 10:
        raise ValueError(
            f"Expected 10 logits, got {len(output)}"
        )

    return torch.tensor(output, dtype=torch.float64)


def main():
    torch.set_num_threads(4)

    model = MNISTClassifier()
    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location="cpu",
            weights_only=True
        )
    )
    model.eval()

    dataset = datasets.MNIST(
        root=DATA_PATH,
        train=False,
        download=False,
        transform=transforms.ToTensor()
    )

    equal_predictions = 0
    python_correct = 0
    cpp_correct = 0
    max_error = 0.0
    numerical_failures = 0

    with torch.inference_mode():
        for i in range(SAMPLES):
            image, label = dataset[i]

            python_logits = model(
                image.unsqueeze(0)
            ).squeeze(0).to(torch.float64)

            cpp_logits = predict_cpp(image)

            python_digit = int(
                python_logits.argmax().item()
            )
            cpp_digit = int(
                cpp_logits.argmax().item()
            )

            error = (
                python_logits - cpp_logits
            ).abs().max().item()

            max_error = max(max_error, error)

            equal_predictions += (
                python_digit == cpp_digit
            )

            python_correct += (
                python_digit == label
            )

            cpp_correct += (
                cpp_digit == label
            )

            numerical_failures += (
                error >= TOLERANCE
            )

            if (i + 1) % 50 == 0:
                print(f"Checked {i + 1}/{SAMPLES}")

    print("\n=== VALIDATION RESULTS ===")
    print(f"Samples: {SAMPLES}")
    print(
        f"Matching predictions: "
        f"{equal_predictions}/{SAMPLES}"
    )
    print(
        f"PyTorch accuracy: "
        f"{python_correct / SAMPLES:.2%}"
    )
    print(
        f"InferForge accuracy: "
        f"{cpp_correct / SAMPLES:.2%}"
    )
    print(f"Maximum logit error: {max_error:.8f}")
    print(
        f"Numerical failures: "
        f"{numerical_failures}"
    )

    assert equal_predictions == SAMPLES
    assert numerical_failures == 0

    print("\nPASS: InferForge matches PyTorch!")


if __name__ == "__main__":
    main()
