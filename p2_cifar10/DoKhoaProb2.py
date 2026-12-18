"""CPSC 476 Problem 2: CIFAR-10 classification and debugger demonstration.

Reconstructed using the network specified in the exam and the official
PyTorch Training a Classifier tutorial, rather than the missing notebook.
Reference: https://docs.pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html
"""

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parent


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x):
        # Split the original nested expressions to make debugging easier.
        x = self.conv1(x)   # BREAKPOINT HERE: [N, 3, 32, 32] -> [N, 6, 28, 28]
        x = F.relu(x)
        x = self.pool(x)   # [N, 6, 14, 14]
        x = self.conv2(x)  # [N, 16, 10, 10]
        x = F.relu(x)
        x = self.pool(x)   # [N, 16, 5, 5]
        x = torch.flatten(x, 1)  # [N, 400]
        x = F.relu(self.fc1(x))  # [N, 120]
        x = F.relu(self.fc2(x))  # [N, 84]
        x = self.fc3(x)         # [N, 10] logits
        return x


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args()

    torch.manual_seed(42)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    trainset = datasets.CIFAR10(
        root=ROOT / "data", train=True, download=True, transform=transform
    )
    testset = datasets.CIFAR10(
        root=ROOT / "data", train=False, download=True, transform=transform
    )
    print(f"Training examples: {len(trainset):,}")
    print(f"Test examples: {len(testset):,}")
    if args.download_only:
        return

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )
    print(f"Training device: {device}")

    trainloader = DataLoader(
        trainset, batch_size=64, shuffle=True, num_workers=0
    )
    testloader = DataLoader(
        testset, batch_size=64, shuffle=False, num_workers=0
    )

    net = Net().to(device)
    print(net)
    print("Trainable parameters:", sum(p.numel() for p in net.parameters()))

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(net.parameters(), lr=0.001, momentum=0.9)

    for epoch in range(args.epochs):
        net.train()
        loss_sum = 0.0
        total = 0
        for i, (images, labels) in enumerate(trainloader, start=1):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = net(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            loss_sum += loss.item() * labels.size(0)
            total += labels.size(0)
            if i % 100 == 0 or i == 1:
                print(f"Epoch {epoch + 1}/{args.epochs}, batch {i}/{len(trainloader)}, loss {loss.item():.4f}")
        print(f"Epoch {epoch + 1} mean loss: {loss_sum / total:.4f}")

    torch.save(net.state_dict(), ROOT / "cifar10_model.pt")
    print("Saved model: cifar10_model.pt")

    net.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in testloader:
            images, labels = images.to(device), labels.to(device)
            logits = net(images)
            predicted = logits.argmax(dim=1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

    print(f"Test accuracy: {100 * correct / total:.2f}% ({correct}/{total})")


if __name__ == "__main__":
    main()
