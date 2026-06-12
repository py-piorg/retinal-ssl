# Minimal SimCLR pretraining for a ResNet-18 backbone on UNLABELED images.
# Run this once; it saves a backbone checkpoint that build_model("ssl", ssl_ckpt=...) loads.
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from torchvision import models
from config import device, IMG_SIZE, IMAGENET_MEAN, IMAGENET_STD

ssl_aug = T.Compose([
    T.RandomResizedCrop(IMG_SIZE, scale=(0.5, 1.0)),
    T.RandomHorizontalFlip(),
    T.ColorJitter(0.4, 0.4, 0.4, 0.1),
    T.RandomGrayscale(p=0.2),
    T.ToTensor(),
    T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

class TwoCropDataset(Dataset):
    def __init__(self, image_paths, aug):
        self.paths = image_paths
        self.aug = aug
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.aug(img), self.aug(img)

class SimCLRNet(nn.Module):
    def __init__(self, proj_dim=128):
        super().__init__()
        backbone = models.resnet18(weights=None)
        self.feat_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.proj = nn.Sequential(
            nn.Linear(self.feat_dim, 512), nn.ReLU(),
            nn.Linear(512, proj_dim))
    def forward(self, x):
        return F.normalize(self.proj(self.backbone(x)), dim=1)

def nt_xent(z1, z2, temp=0.5):
    N = z1.size(0)
    z = torch.cat([z1, z2], 0)
    sim = z @ z.t() / temp
    sim.fill_diagonal_(-9e15)
    targets = torch.arange(N, device=z.device)
    targets = torch.cat([targets + N, targets], 0)
    return F.cross_entropy(sim, targets)

def pretrain(image_paths, epochs=20, batch_size=128, lr=1e-3, out_ckpt="ssl_backbone.pt"):
    ds = TwoCropDataset(image_paths, ssl_aug)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True,
                    num_workers=2, pin_memory=True, drop_last=True)
    net = SimCLRNet().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    for ep in range(epochs):
        net.train(); total = 0.0
        for v1, v2 in dl:
            v1, v2 = v1.to(device), v2.to(device)
            loss = nt_xent(net(v1), net(v2))
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item()
        print("[SSL] epoch %d/%d  loss=%.3f" % (ep + 1, epochs, total / len(dl)))
    torch.save(net.backbone.state_dict(), out_ckpt)
    print("Saved", out_ckpt)
    return out_ckpt
