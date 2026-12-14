import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from pathlib import Path

WEIGHTS_PATH = Path(__file__).with_name("digit_cnn.pt")

class DigitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(in_channels=1, out_channels=8, kernel_size=3)

        self.relu = nn.ReLU()
        self.flatten = nn.Flatten()
        self.classifier = nn.Linear(8 * 26 * 26, 10)

    def forward(self, image):
        maps = self.conv(image)
        activated = self.relu(maps)
        features = self.flatten(activated)
        scores = self.classifier(features)
        return scores

def train():
    dataset = datasets.MNIST(
        root="data",
        train=True,
        download=True,
        transform=transforms.ToTensor(),
    )

    loader = DataLoader(dataset, batch_size=32, shuffle=True)
    images, labels = next(iter(loader))

    model = DigitCNN()
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    for batch_number, (images, labels) in enumerate(loader, start=1):
        optimizer.zero_grad()
        scores = model(images)
        loss = loss_fn(scores, labels)
        loss.backward()
        optimizer.step()

        if batch_number % 200 == 0:
            print(f"Batch {batch_number}: loss {loss.item():.4f}")

    torch.save(model.state_dict(), WEIGHTS_PATH)

def predict(image):
    model = DigitCNN()
    model.load_state_dict(
        torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True)
    )
    model.eval()

    image_tensor = transforms.ToTensor()(image).unsqueeze(0)

    with torch.no_grad():
        scores = model(image_tensor)
        return scores.argmax(dim=1).item()

if __name__ == "__main__":
    train()