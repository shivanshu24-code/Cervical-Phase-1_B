import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm
import os
from dataset import CervicalDataset
from model import CNN_MultiArea
from collections import Counter
device = "cuda" if torch.cuda.is_available() else "cpu"

DATA_ROOT = r"c:\Users\Dr-ShalluSharma\Desktop\Cervical_Dataset-2026\cervical_dataset-2026\cervical_dataset"

train_tf = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

val_tf = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

train_ds = CervicalDataset(os.path.join(DATA_ROOT,"train"), train_tf)
labels_list = [label for _, label in train_ds]
class_counts = Counter(labels_list)

num_classes = 3
counts = torch.tensor([class_counts[i] for i in range(num_classes)], dtype=torch.float)

# ---- Smoothed inverse sqrt weights ----
class_weights = 1.0 / torch.sqrt(counts)
class_weights = class_weights / class_weights.sum() * num_classes
class_weights = class_weights.to(device)

print("Class counts:", counts)
print("Class weights:", class_weights)
val_ds = CervicalDataset(os.path.join(DATA_ROOT,"validation"), val_tf)

train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=0)

model = CNN_MultiArea().to(device)

# Freeze CNN backbone
# Freeze everything first
for p in model.cnn.parameters():
    p.requires_grad = False

# Unfreeze only layer4
for name, param in model.cnn.named_parameters():
    if "layer4" in name:
        param.requires_grad = True

criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = torch.optim.Adam([
    {"params": model.attention.parameters(), "lr": 1e-4},
    {"params": model.classifier.parameters(), "lr": 1e-4},
    {"params": model.cnn.layer4.parameters(), "lr": 5e-5}
])

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())

print(f"Trainable params: {trainable}")
print(f"Total params: {total}")

EPOCHS = 35

for epoch in range(EPOCHS):

    model.train()
    total_loss = 0

    loop = tqdm(train_loader)

    for imgs, labels in loop:

        imgs, labels = imgs.to(device), labels.to(device)

        logits = model(imgs)   # <-- FIXED

        loss = criterion(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        loop.set_description(f"Epoch {epoch+1}")
        loop.set_postfix(loss=loss.item())

    print("Avg Loss:", total_loss/len(train_loader))

torch.save(model.state_dict(),"phase1c_multi_area.pth")
