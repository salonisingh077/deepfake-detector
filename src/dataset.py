import os
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt

# ── Paths ──────────────────────────────────────────────
REAL_DIR = "data/real_vs_fake/real-vs-fake/train/real"
FAKE_DIR = "data/real_vs_fake/real-vs-fake/train/fake"

# ── Transforms ─────────────────────────────────────────
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ── Dataset Class ───────────────────────────────────────
class DeepfakeDataset(Dataset):
    def __init__(self, real_dir, fake_dir, transform=None):
        self.transform = transform
        self.samples = []

        for img_name in os.listdir(real_dir):
            self.samples.append((os.path.join(real_dir, img_name), 0))

        for img_name in os.listdir(fake_dir):
            self.samples.append((os.path.join(fake_dir, img_name), 1))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


# ── Sanity Check ────────────────────────────────────────
if __name__ == "__main__":
    dataset = DeepfakeDataset(REAL_DIR, FAKE_DIR, transform=train_transform)
    loader  = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=0)

    print(f"Total images: {len(dataset)}")
    print(f"Total batches: {len(loader)}")

    images, labels = next(iter(loader))
    print(f"Batch shape: {images.shape}")
    print(f"Sample labels: {labels.tolist()[:10]}")

    # show 8 sample images
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]
    for i, ax in enumerate(axes.flat):
        img = images[i].permute(1, 2, 0).numpy()
        img = (img * std) + mean
        img = img.clip(0, 1)
        ax.imshow(img)
        ax.set_title("Real" if labels[i] == 0 else "Fake")
        ax.axis("off")
    plt.suptitle("Sample batch", fontsize=13)
    plt.tight_layout()
    plt.savefig("notebooks/sample_batch.png")
    plt.show()
    print("Done! Image saved to notebooks/sample_batch.png")