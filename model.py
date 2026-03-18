import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


# ----------------------------------------------------------
# Multi-Area Attention (Sigmoid version)
# ----------------------------------------------------------

class MultiAreaAttention(nn.Module):

    def __init__(self, in_channels, num_classes=3):
        super().__init__()

        self.num_classes = num_classes

        self.attention_conv = nn.Conv2d(
            in_channels,
            num_classes,
            kernel_size=1
        )

    def forward(self, F_cnn):

        # B x num_classes x H x W
        attention_maps = self.attention_conv(F_cnn)

        # Independent attention per class (no competition)
        attention_maps = torch.sigmoid(attention_maps)

        # Apply attention to features
        attended = 0
        for i in range(self.num_classes):
            A = attention_maps[:, i:i+1, :, :]
            attended += F_cnn * A

        return attended, attention_maps


# ----------------------------------------------------------
# CNN + Multi-Area Attention Model
# ----------------------------------------------------------

class CNN_MultiArea(nn.Module):

    def __init__(self, num_classes=3):
        super().__init__()

        self.num_classes = num_classes

        backbone = models.resnet50(weights="IMAGENET1K_V1")

        # Keep full backbone structure
        self.cnn = backbone

        self.attention = MultiAreaAttention(2048, num_classes)

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(2048, num_classes)

    def forward(self, x, return_attention=False):

        input_size = x.shape[-2:]

        # ---- ResNet Forward Manually (until layer4) ----
        x = self.cnn.conv1(x)
        x = self.cnn.bn1(x)
        x = self.cnn.relu(x)
        x = self.cnn.maxpool(x)

        x = self.cnn.layer1(x)
        x = self.cnn.layer2(x)
        x = self.cnn.layer3(x)
        x = self.cnn.layer4(x)

        F_cnn = x

        # ---- Attention ----
        F_area, attention_maps = self.attention(F_cnn)

        # ---- Classification ----
        pooled = self.pool(F_area).flatten(1)
        logits = self.classifier(pooled)

        if return_attention:

            attention_maps_up = F.interpolate(
                attention_maps,
                size=input_size,
                mode="bilinear",
                align_corners=False
            )

            preds = torch.argmax(logits, dim=1)

            selected_maps = []
            for i in range(len(preds)):
                selected_maps.append(
                    attention_maps_up[i, preds[i]].unsqueeze(0)
                )

            selected_maps = torch.stack(selected_maps)

            return logits, selected_maps, attention_maps_up

        return logits