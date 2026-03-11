# ReID feature extractor for appearance-based ID matching.
# Uses ResNet50 backbone + BNNeck matching FastReID checkpoint structure.
# Compatible with FastReID MSMT17 pretrained weights (BoT R50).

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
from torchvision import transforms
from torchvision.models.resnet import Bottleneck


class ResNet50Backbone(nn.Module):
    """ResNet50 backbone matching FastReID's key naming: backbone.conv1, backbone.layer1, etc."""
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(64, 64, 256, 3)
        self.layer2 = self._make_layer(256, 128, 512, 4, stride=2)
        self.layer3 = self._make_layer(512, 256, 1024, 6, stride=2)
        self.layer4 = self._make_layer(1024, 512, 2048, 3, stride=2)

    def _make_layer(self, inplanes, planes, outplanes, blocks, stride=1):
        downsample = None
        if stride != 1 or inplanes != outplanes:
            downsample = nn.Sequential(
                nn.Conv2d(inplanes, outplanes, 1, stride=stride, bias=False),
                nn.BatchNorm2d(outplanes),
            )
        layers = [Bottleneck(inplanes, planes, stride=stride, downsample=downsample)]
        for _ in range(1, blocks):
            layers.append(Bottleneck(outplanes, planes))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x


class ReIDNet(nn.Module):
    """ResNet50 + BNNeck for ReID, matching FastReID checkpoint key structure."""
    def __init__(self):
        super().__init__()
        self.backbone = ResNet50Backbone()
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        # Match FastReID key: heads.bnneck.weight (direct BN, not Sequential)
        self.heads = nn.Module()
        self.heads.bnneck = nn.BatchNorm1d(2048)
        self.heads.bnneck.bias.requires_grad_(False)

    def forward(self, x):
        feat = self.backbone(x)
        feat = self.pool(feat).flatten(1)  # (B, 2048)
        feat = self.heads.bnneck(feat)
        return feat


class ReIDExtractor:
    """
    Extract L2-normalized ReID features from bounding box crops.

    Args:
        model_path: Path to FastReID pretrained weights (.pth).
        device: torch device string.
    """
    def __init__(self, model_path: str, device: str = "cuda"):
        self.device = torch.device(device)
        self.feat_dim = 2048

        self.model = ReIDNet()
        if model_path and model_path.strip():
            state = torch.load(model_path, map_location="cpu", weights_only=False)
            if "model" in state:
                state = state["model"]
            # Filter out keys we don't need (classifier, pixel_mean/std, etc.)
            model_keys = set(self.model.state_dict().keys())
            filtered = {k: v for k, v in state.items() if k in model_keys}
            skipped = [k for k in state.keys() if k not in model_keys]
            missing, unexpected = self.model.load_state_dict(filtered, strict=False)
            loaded = len(filtered) - len(unexpected)
            print(f"[ReID] Loaded {loaded}/{len(model_keys)} keys from {model_path}")
            if missing:
                print(f"[ReID] Missing keys: {missing[:5]}{'...' if len(missing) > 5 else ''}")
            if skipped:
                print(f"[ReID] Skipped {len(skipped)} checkpoint keys (classifier/pixel stats)")
        else:
            print("[ReID] No weights provided, using random init (not recommended)")

        self.model.to(self.device).eval()

        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])
        self.input_h = 256
        self.input_w = 128

    @torch.no_grad()
    def extract(self, frame_bgr: np.ndarray, boxes_xyxy_pixel: np.ndarray) -> torch.Tensor:
        """
        Extract ReID features for bounding box crops.

        Args:
            frame_bgr: Original frame in BGR format (H, W, 3).
            boxes_xyxy_pixel: Bounding boxes in pixel coordinates (N, 4) [x1,y1,x2,y2].

        Returns:
            L2-normalized feature tensor (N, feat_dim) on self.device.
        """
        n = len(boxes_xyxy_pixel)
        if n == 0:
            return torch.zeros((0, self.feat_dim), device=self.device)

        img_h, img_w = frame_bgr.shape[:2]
        crops = []

        for i in range(n):
            x1, y1, x2, y2 = boxes_xyxy_pixel[i]
            # Clamp to image bounds
            x1 = max(0, int(x1))
            y1 = max(0, int(y1))
            x2 = min(img_w, int(x2))
            y2 = min(img_h, int(y2))

            if x2 <= x1 or y2 <= y1:
                crop = np.zeros((self.input_h, self.input_w, 3), dtype=np.uint8)
            else:
                crop = frame_bgr[y1:y2, x1:x2]
                crop = cv2.resize(crop, (self.input_w, self.input_h))

            crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            crops.append(self.transform(crop_rgb))

        batch = torch.stack(crops).to(self.device)
        features = self.model(batch)  # (N, feat_dim)
        features = F.normalize(features, p=2, dim=1)
        return features
