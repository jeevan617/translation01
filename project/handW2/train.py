import os
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm

# ------------------------------
# CONFIG
# ------------------------------
DATASET_DIR = "/Users/karthikm/Downloads/handW2/Dataset/train"
BATCH_SIZE = 32
EPOCHS = 30
LR = 1e-4

# ------------------------------
# CUSTOM DATASET
# ------------------------------
class HandwritingDataset(Dataset):
    def __init__(self, root):
        self.root = root
        self.samples = []
        self.gender_encoder = LabelEncoder()
        self.hand_encoder = LabelEncoder()
        self.age_encoder = LabelEncoder()

        genders, hands, ages = [], [], []

        for gender in os.listdir(root):
            g_path = os.path.join(root, gender)
            if not os.path.isdir(g_path):
                continue

            for hand in os.listdir(g_path):
                h_path = os.path.join(g_path, hand)
                if not os.path.isdir(h_path):
                    continue

                for age in os.listdir(h_path):
                    a_path = os.path.join(h_path, age)
                    if not os.path.isdir(a_path):
                        continue

                    for img in os.listdir(a_path):
                        if img.lower().endswith((".png", ".jpg", ".jpeg")):
                            self.samples.append((os.path.join(a_path, img), gender, hand, age))
                            genders.append(gender)
                            hands.append(hand)
                            ages.append(age)

        self.gender_encoder.fit(genders)
        self.hand_encoder.fit(hands)
        self.age_encoder.fit(ages)

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, gender, hand, age = self.samples[idx]
        img = Image.open(path).convert("RGB")
        img = self.transform(img)

        return (
            img,
            torch.tensor(self.gender_encoder.transform([gender])[0]),
            torch.tensor(self.hand_encoder.transform([hand])[0]),
            torch.tensor(self.age_encoder.transform([age])[0]),
        )

# ------------------------------
# MODEL (ResNet-50 Multi-Task)
# ------------------------------
class MultiTaskResNet(nn.Module):
    def __init__(self, num_gender, num_hand, num_age):
        super().__init__()
        self.model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        in_features = self.model.fc.in_features
        self.model.fc = nn.Identity()

        self.fc_gender = nn.Linear(in_features, num_gender)
        self.fc_hand = nn.Linear(in_features, num_hand)
        self.fc_age = nn.Linear(in_features, num_age)

    def forward(self, x):
        x = self.model(x)
        return self.fc_gender(x), self.fc_hand(x), self.fc_age(x)

# ------------------------------
# TRAINING LOOP
# ------------------------------
def train():
    print("Loading dataset...")
    dataset = HandwritingDataset(DATASET_DIR)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print("Using device:", device)

    model = MultiTaskResNet(
        num_gender=len(dataset.gender_encoder.classes_),
        num_hand=len(dataset.hand_encoder.classes_),
        num_age=len(dataset.age_encoder.classes_),
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    # TRAIN LOOP
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0

        loop = tqdm(loader, desc=f"Epoch {epoch+1}/{EPOCHS}")

        for images, g, h, a in loop:
            images = images.to(device)
            g, h, a = g.to(device), h.to(device), a.to(device)

            optimizer.zero_grad()

            pred_g, pred_h, pred_a = model(images)

            loss = (
                criterion(pred_g, g) +
                criterion(pred_h, h) +
                criterion(pred_a, a)
            )

            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            loop.set_postfix(loss=loss.item())

        print(f"Epoch {epoch+1}/{EPOCHS}  Total Loss: {total_loss:.4f}")

    torch.save(model.state_dict(), "handwriting.pth")
    print("✅ Model saved successfully!")

# ------------------------------
if __name__ == "__main__":
    train()