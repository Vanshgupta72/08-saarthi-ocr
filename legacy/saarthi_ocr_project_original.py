import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from PIL import Image

# -----------------------------
# Class names (digits + letters)
# -----------------------------
DIGITS = list("०१२३४५६७८९")
CHARS = [
    "अ","आ","इ","ई","उ","ऊ","ऋ","ए","ऐ","ओ","औ",
    "क","ख","ग","घ","ङ",
    "च","छ","ज","झ","ञ",
    "ट","ठ","ड","ढ","ण",
    "त","थ","द","ध","न",
    "प","फ","ब","भ","म",
    "य","र","ल","व",
    "श","ष","स","ह"
]
CLASS_NAMES = DIGITS + CHARS[:36]  # total 46 classes

# -----------------------------
# CNN Model
# -----------------------------
class DevnagriCNN(nn.Module):
    def __init__(self, num_classes=46):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.pool = nn.MaxPool2d(2,2)
        self.dropout = nn.Dropout(0.25)
        self.fc1 = nn.Linear(128*8*8, 256)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):
        x = F.relu(self.conv1(x))         # 32x32
        x = self.pool(F.relu(self.conv2(x)))  # 16x16
        x = self.pool(F.relu(self.conv3(x)))  # 8x8
        x = self.dropout(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)

# -----------------------------
# Dataset Loader
# -----------------------------
def load_devnagri(data_dir="data/devnagri", batch_size=64, num_workers=2):
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((32,32)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    train = datasets.ImageFolder(root=f"{data_dir}/train", transform=transform)
    test = datasets.ImageFolder(root=f"{data_dir}/test", transform=transform)

    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    test_loader = DataLoader(test, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, test_loader, train.classes

# -----------------------------
# Training Function
# -----------------------------
def train_model(epochs=10, lr=0.001, save_path="models/devnagri_cnn.pth"):
    os.makedirs("models", exist_ok=True)
    train_loader, _, folder_classes = load_devnagri()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DevnagriCNN(num_classes=len(folder_classes)).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        model.train()
        running_loss, total, correct = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        train_loss = running_loss / total
        train_acc = correct / total
        print(f"Epoch {epoch+1}/{epochs} - loss: {train_loss:.4f} - acc: {train_acc:.4f}")

    torch.save(model.state_dict(), save_path)
    print(f"Saved model to {save_path}")

# -----------------------------
# Evaluation Function
# -----------------------------
def evaluate_model(model_path="models/devnagri_cnn.pth"):
    _, test_loader, folder_classes = load_devnagri()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DevnagriCNN(num_classes=len(folder_classes)).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    total, correct = 0, 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    acc = correct / total if total else 0.0
    print(f"Test accuracy: {acc:.4f}")

# -----------------------------
# Prediction Function
# -----------------------------
def predict_single(image_path, model_path="models/devnagri_cnn.pth", classes=CLASS_NAMES):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DevnagriCNN(num_classes=len(classes)).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((32,32)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    img = Image.open(image_path).convert("RGB")
    img_t = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(img_t)
        idx = logits.argmax(dim=1).item()
    return classes[idx], idx

# -----------------------------
# CLI Entrypoint
# -----------------------------
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Devnagri OCR Project")
    parser.add_argument("--train", action="store_true", help="Train the model")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate the model")
    parser.add_argument("--predict", type=str, help="Predict a single image path")
    args = parser.parse_args()

    if args.train:
        train_model()
    elif args.evaluate:
        evaluate_model()
    elif args.predict:
        char, idx = predict_single(args.predict)
        print(f"Predicted: {char} (class index={idx})")
    else:
        parser.print_help()