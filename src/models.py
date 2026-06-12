# Model builder for each arm.
import torch
import torch.nn as nn
from torchvision import models
from config import NUM_CLASSES

def build_model(arm, ssl_ckpt=None):
    # arm: "scratch" | "transfer" | "ssl"
    if arm == "transfer":
        m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    elif arm == "scratch":
        m = models.resnet18(weights=None)
    elif arm == "ssl":
        m = models.resnet18(weights=None)
        if ssl_ckpt:
            sd = torch.load(ssl_ckpt, map_location="cpu")
            m.load_state_dict(sd, strict=False)
    else:
        raise ValueError("unknown arm: " + str(arm))
    m.fc = nn.Linear(m.fc.in_features, NUM_CLASSES)
    return m
