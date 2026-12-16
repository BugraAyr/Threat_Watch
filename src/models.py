import torch
import torch.nn as nn
from torchvision.models import mobilenet_v3_large, MobileNet_V3_Large_Weights


class FeatureCNN(nn.Module):
    """ImageNet ön eğitimli MobileNetV3-Large; kare başına 960 boyutlu özellik."""
    def __init__(self, pretrained=True):
        super().__init__()
        m = mobilenet_v3_large(weights=MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None)
        self.features = m.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.out_dim = 960

    def forward(self, x):  # B,T,C,H,W
        B, T = x.shape[:2]
        f = self.pool(self.features(x.flatten(0, 1))).flatten(1)
        return f.view(B, T, -1)


class MeanPoolModel(nn.Module):
    """(a) Taban: kare başına CNN + zaman ortalaması + doğrusal sınıflayıcı."""
    def __init__(self, pretrained=True):
        super().__init__()
        self.cnn = FeatureCNN(pretrained)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(self.cnn.out_dim, 2))

    def forward(self, x):
        return self.head(self.cnn(x).mean(1))


class CnnGru(nn.Module):
    """(b) Ana model: aynı CNN + çift yönlü GRU (zamansal ilişki)."""
    def __init__(self, pretrained=True, hidden=256):
        super().__init__()
        self.cnn = FeatureCNN(pretrained)
        self.gru = nn.GRU(self.cnn.out_dim, hidden, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(hidden * 2, 2))

    def forward(self, x):
        o, _ = self.gru(self.cnn(x))
        return self.head(o.mean(1))


def build(name, pretrained=True):
    return {"baseline": MeanPoolModel, "gru": CnnGru}[name](pretrained)
