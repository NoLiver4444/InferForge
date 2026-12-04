
from pathlib import Path
import json
import random

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUT = ROOT / "artifacts"

SEED = 42
EPOCHS = 5
BATCH_SIZE = 128
LEARNING_RATE = 0.001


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


def evaluate(model, loader, criterion):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.inference_mode():
        for images, labels in loader:
            logits = model(images)
            loss = criterion(logits, labels)

            count = labels.size(0)
            total_loss += loss.item() * count
            correct += (
                logits.argmax(dim=1) == labels
            ).sum().item()
            total += count

    return total_loss / total, correct / total


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    random.seed(SEED)
    torch.manual_seed(SEED)

    # Используем CPU для воспроизводимой
    # сверки результатов с C++.
    torch.set_num_threads(4)

    transform = transforms.ToTensor()

    train_dataset = datasets.MNIST(
        root=DATA,
        train=True,
        download=True,
        transform=transform
    )

    test_dataset = datasets.MNIST(
        root=DATA,
        train=False,
        download=True,
        transform=transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    model = MNISTClassifier()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    criterion = nn.CrossEntropyLoss()
    history = []

    for epoch in range(EPOCHS):
        model.train()
        train_loss_sum = 0.0
        train_correct = 0
        train_total = 0

        for images, labels in train_loader:
            optimizer.zero_grad()

            logits = model(images)
            loss = criterion(logits, labels)

            loss.backward()
            optimizer.step()

            count = labels.size(0)

            train_loss_sum += loss.item() * count
            train_correct += (
                logits.argmax(dim=1) == labels
            ).sum().item()
            train_total += count

        train_loss = train_loss_sum / train_total
        train_acc = train_correct / train_total

        test_loss, test_acc = evaluate(
            model, test_loader, criterion
        )

        record = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "test_loss": test_loss,
            "test_accuracy": test_acc
        }

        history.append(record)

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"train_loss={train_loss:.4f} | "
            f"train_acc={train_acc:.2%} | "
            f"test_loss={test_loss:.4f} | "
            f"test_acc={test_acc:.2%}"
        )

    torch.save(
        model.state_dict(),
        OUTPUT / "mnist_mlp.pth"
    )

    (OUTPUT / "training_history.json").write_text(
        json.dumps(history, indent=2),
        encoding="utf-8"
    )

    # Контрольный образец для сравнения
    # численного результата PyTorch и C++.
    model.eval()
    image, label = test_dataset[0]

    with torch.inference_mode():
        logits = model(
            image.unsqueeze(0)
        ).squeeze(0)

    reference = {
        "model_id": "mnist_mlp",
        "input": image.flatten().tolist(),
        "expected_label": int(label),
        "predicted_label": int(logits.argmax().item()),
        "logits": logits.tolist()
    }

    (OUTPUT / "reference_sample.json").write_text(
        json.dumps(reference, indent=2),
        encoding="utf-8"
    )

    print("\nTraining completed")
    print("Saved:", OUTPUT / "mnist_mlp.pth")
    print("Saved:", OUTPUT / "training_history.json")
    print("Saved:", OUTPUT / "reference_sample.json")


if __name__ == "__main__":
    main()
