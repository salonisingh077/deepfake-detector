import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
import matplotlib.pyplot as plt
from tqdm import tqdm
import json

from dataset import DeepfakeDataset
from model import build_model

# ── Config ─────────────────────────────────────────────
REAL_DIR    = "data/real_vs_fake/real-vs-fake/train/real"
FAKE_DIR    = "data/real_vs_fake/real-vs-fake/train/fake"
BATCH_SIZE  = 16
EPOCHS      = 5
LR          = 1e-4
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Using device: {DEVICE}")

# ── Transforms ─────────────────────────────────────────
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ── Dataset & Split ─────────────────────────────────────
print("Loading dataset...")
full_dataset = DeepfakeDataset(REAL_DIR, FAKE_DIR, transform=train_transform)

train_size = int(0.9 * len(full_dataset))
val_size   = len(full_dataset) - train_size
train_set, val_set = random_split(full_dataset, [train_size, val_size])
val_set.dataset.transform = val_transform

train_loader = DataLoader(train_set, batch_size=BATCH_SIZE,
                          shuffle=True, num_workers=0)
val_loader   = DataLoader(val_set,   batch_size=BATCH_SIZE,
                          shuffle=False, num_workers=0)

print(f"Train samples: {len(train_set)}")
print(f"Val samples:   {len(val_set)}")

# ── Model ───────────────────────────────────────────────
model     = build_model().to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer,
                                             step_size=2, gamma=0.5)

# ── Training Loop ───────────────────────────────────────
history = {"train_loss": [], "val_loss": [],
           "train_acc":  [], "val_acc":  []}

best_val_acc = 0.0

for epoch in range(EPOCHS):
    # ── Train ──
    model.train()
    running_loss, correct, total = 0.0, 0, 0

    loop = tqdm(train_loader,
                desc=f"Epoch {epoch+1}/{EPOCHS} [Train]")
    for images, labels in loop:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss    = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted  = outputs.max(1)
        total        += labels.size(0)
        correct      += predicted.eq(labels).sum().item()

        loop.set_postfix(loss=loss.item(),
                         acc=f"{100.*correct/total:.1f}%")

    train_loss = running_loss / len(train_loader)
    train_acc  = 100. * correct / total

    # ── Validate ──
    model.eval()
    val_loss, val_correct, val_total = 0.0, 0, 0

    with torch.no_grad():
        for images, labels in tqdm(val_loader,
                                   desc=f"Epoch {epoch+1}/{EPOCHS} [Val]"):
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs        = model(images)
            loss           = criterion(outputs, labels)

            val_loss    += loss.item()
            _, predicted = outputs.max(1)
            val_total   += labels.size(0)
            val_correct += predicted.eq(labels).sum().item()

    val_loss = val_loss / len(val_loader)
    val_acc  = 100. * val_correct / val_total

    # ── Save best model ──
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), "models/best_model.pth")
        print(f"  ✓ Best model saved! Val Acc: {val_acc:.2f}%")

    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)
    history["train_acc"].append(train_acc)
    history["val_acc"].append(val_acc)

    scheduler.step()

    print(f"Epoch {epoch+1}: "
          f"Train Loss={train_loss:.4f}, Train Acc={train_acc:.2f}% | "
          f"Val Loss={val_loss:.4f},   Val Acc={val_acc:.2f}%")

# ── Save history & plot ─────────────────────────────────
with open("notebooks/history.json", "w") as f:
    json.dump(history, f)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

ax1.plot(history["train_loss"], label="Train Loss")
ax1.plot(history["val_loss"],   label="Val Loss")
ax1.set_title("Loss over Epochs")
ax1.set_xlabel("Epoch")
ax1.legend()

ax2.plot(history["train_acc"], label="Train Acc")
ax2.plot(history["val_acc"],   label="Val Acc")
ax2.set_title("Accuracy over Epochs")
ax2.set_xlabel("Epoch")
ax2.legend()

plt.tight_layout()
plt.savefig("notebooks/training_curves.png")
plt.show()

print(f"\nTraining complete! Best Val Accuracy: {best_val_acc:.2f}%")
print("Model saved to models/best_model.pth")
print("Curves saved to notebooks/training_curves.png")