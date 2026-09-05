import torch
import torch.nn as nn
import torch.nn.functional as F


class SegmentationCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1_conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.enc1_bn1 = nn.BatchNorm2d(32)
        self.enc1_conv2 = nn.Conv2d(32, 32, 3, padding=1)
        self.enc1_bn2 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(2)

        self.enc2_conv1 = nn.Conv2d(32, 64, 3, padding=1)
        self.enc2_bn1 = nn.BatchNorm2d(64)
        self.enc2_conv2 = nn.Conv2d(64, 64, 3, padding=1)
        self.enc2_bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2)

        self.enc3_conv1 = nn.Conv2d(64, 128, 3, padding=1)
        self.enc3_bn1 = nn.BatchNorm2d(128)
        self.enc3_conv2 = nn.Conv2d(128, 128, 3, padding=1)
        self.enc3_bn2 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(2)

        self.dec3_conv1 = nn.Conv2d(256, 64, 3, padding=1)
        self.dec3_bn1 = nn.BatchNorm2d(64)
        self.dec3_conv2 = nn.Conv2d(64, 64, 3, padding=1)
        self.dec3_bn2 = nn.BatchNorm2d(64)

        self.dec2_conv1 = nn.Conv2d(128, 32, 3, padding=1)
        self.dec2_bn1 = nn.BatchNorm2d(32)
        self.dec2_conv2 = nn.Conv2d(32, 32, 3, padding=1)
        self.dec2_bn2 = nn.BatchNorm2d(32)

        self.dec1_conv1 = nn.Conv2d(64, 32, 3, padding=1)
        self.dec1_bn1 = nn.BatchNorm2d(32)
        self.dec1_conv2 = nn.Conv2d(32, 32, 3, padding=1)
        self.dec1_bn2 = nn.BatchNorm2d(32)

        self.final_conv = nn.Conv2d(32, 1, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        e1 = F.relu(self.enc1_bn1(self.enc1_conv1(x)))
        e1 = F.relu(self.enc1_bn2(self.enc1_conv2(e1)))
        p1 = self.pool1(e1)

        e2 = F.relu(self.enc2_bn1(self.enc2_conv1(p1)))
        e2 = F.relu(self.enc2_bn2(self.enc2_conv2(e2)))
        p2 = self.pool2(e2)

        e3 = F.relu(self.enc3_bn1(self.enc3_conv1(p2)))
        e3 = F.relu(self.enc3_bn2(self.enc3_conv2(e3)))
        p3 = self.pool3(e3)

        d3 = F.interpolate(p3, scale_factor=2, mode='bilinear', align_corners=True)
        d3 = torch.cat([d3, e3], dim=1)
        d3 = F.relu(self.dec3_bn1(self.dec3_conv1(d3)))
        d3 = F.relu(self.dec3_bn2(self.dec3_conv2(d3)))

        d2 = F.interpolate(d3, scale_factor=2, mode='bilinear', align_corners=True)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = F.relu(self.dec2_bn1(self.dec2_conv1(d2)))
        d2 = F.relu(self.dec2_bn2(self.dec2_conv2(d2)))

        d1 = F.interpolate(d2, scale_factor=2, mode='bilinear', align_corners=True)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = F.relu(self.dec1_bn1(self.dec1_conv1(d1)))
        d1 = F.relu(self.dec1_bn2(self.dec1_conv2(d1)))

        return self.sigmoid(self.final_conv(d1))


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x):
        identity = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        return F.relu(out)


class ASPP(nn.Module):
    def __init__(self, in_channels, out_channels, rates):
        super().__init__()
        self.conv1x1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
        )
        self.atrous_convs = nn.ModuleList()
        for rate in rates:
            self.atrous_convs.append(nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, padding=rate, dilation=rate, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(),
            ))
        self.global_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.ReLU(),
        )
        self.project = nn.Sequential(
            nn.Conv2d(out_channels * 5, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
        )

    def forward(self, x):
        size = x.shape[2:]
        features = [self.conv1x1(x)]
        for atrous_conv in self.atrous_convs:
            features.append(atrous_conv(x))
        pooled = self.global_pool(x)
        pooled = F.interpolate(pooled, size=size, mode='bilinear', align_corners=True)
        features.append(pooled)
        return self.project(torch.cat(features, dim=1))


class DeepLabV3Plus(nn.Module):
    def __init__(self):
        super().__init__()
        self.initial = nn.Sequential(
            nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(3, stride=2, padding=1),
        )
        self.stage1 = self._make_stage(64, 64, 2, stride=1)
        self.stage2 = self._make_stage(64, 128, 2, stride=2)
        self.stage3 = self._make_stage(128, 256, 2, stride=2)
        self.stage4 = self._make_stage(256, 512, 2, stride=2)

        self.aspp = ASPP(512, 256, [6, 12, 18])

        self.low_level_conv = nn.Sequential(
            nn.Conv2d(64, 48, 1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(),
        )

        self.decoder_conv1 = nn.Sequential(
            nn.Conv2d(256 + 48, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(),
        )
        self.decoder_conv2 = nn.Sequential(
            nn.Conv2d(256, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(),
        )
        self.final_conv = nn.Conv2d(256, 1, 1)
        self.sigmoid = nn.Sigmoid()

    @staticmethod
    def _make_stage(in_channels, out_channels, num_blocks, stride):
        layers = [BasicBlock(in_channels, out_channels, stride)]
        for _ in range(1, num_blocks):
            layers.append(BasicBlock(out_channels, out_channels, 1))
        return nn.Sequential(*layers)

    def forward(self, x):
        input_size = x.shape[2:]
        x = self.initial(x)
        low_level = self.stage1(x)
        x = self.stage2(low_level)
        x = self.stage3(x)
        x = self.stage4(x)

        aspp_out = self.aspp(x)

        low_level_feat = self.low_level_conv(low_level)

        aspp_out = F.interpolate(aspp_out, size=low_level_feat.shape[2:], mode='bilinear', align_corners=True)
        x = torch.cat([aspp_out, low_level_feat], dim=1)
        x = self.decoder_conv1(x)
        x = self.decoder_conv2(x)
        x = self.final_conv(x)
        x = self.sigmoid(x)
        x = F.interpolate(x, size=input_size, mode='bilinear', align_corners=True)
        return x


class HybridCNNTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = nn.Sequential(
            nn.Conv2d(3, 32, 3, 1, 1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, 1, 1), nn.BatchNorm2d(32), nn.ReLU(),
        )
        self.pool1 = nn.MaxPool2d(2)

        self.enc2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(),
        )
        self.pool2 = nn.MaxPool2d(2)

        self.enc3 = nn.Sequential(
            nn.Conv2d(64, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU(),
        )
        self.pool3 = nn.MaxPool2d(2)

        self.pos_encoding = nn.Parameter(torch.randn(1, 8 * 8, 128))
        encoder_layer = nn.TransformerEncoderLayer(d_model=128, nhead=4, dim_feedforward=256, dropout=0.1, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=4)

        self.dec3_conv1 = nn.Conv2d(256, 64, 3, padding=1)
        self.dec3_bn1 = nn.BatchNorm2d(64)
        self.dec3_conv2 = nn.Conv2d(64, 64, 3, padding=1)
        self.dec3_bn2 = nn.BatchNorm2d(64)

        self.dec2_conv1 = nn.Conv2d(128, 32, 3, padding=1)
        self.dec2_bn1 = nn.BatchNorm2d(32)
        self.dec2_conv2 = nn.Conv2d(32, 32, 3, padding=1)
        self.dec2_bn2 = nn.BatchNorm2d(32)

        self.dec1_conv1 = nn.Conv2d(64, 16, 3, padding=1)
        self.dec1_bn1 = nn.BatchNorm2d(16)
        self.dec1_conv2 = nn.Conv2d(16, 16, 3, padding=1)
        self.dec1_bn2 = nn.BatchNorm2d(16)

        self.final_conv = nn.Conv2d(16, 1, 1)
        self.sigmoid = nn.Sigmoid()

    def _position_encoding(self, height, width):
        """Resize the learned 8 x 8 grid for higher-resolution training.

        The stored parameter keeps its original shape, so the published
        64 x 64 checkpoint remains fully compatible. Interpolation is only
        used when a training run selects a larger input resolution.
        """
        if (height, width) == (8, 8):
            return self.pos_encoding
        grid = self.pos_encoding.reshape(1, 8, 8, 128).permute(0, 3, 1, 2)
        grid = F.interpolate(
            grid, size=(height, width), mode="bilinear", align_corners=False
        )
        return grid.permute(0, 2, 3, 1).reshape(1, height * width, 128)

    def forward(self, x):
        e1 = self.enc1(x)
        p1 = self.pool1(e1)

        e2 = self.enc2(p1)
        p2 = self.pool2(e2)

        e3 = self.enc3(p2)
        p3 = self.pool3(e3)

        B, C, H, W = p3.shape
        t = p3.flatten(2).permute(0, 2, 1)
        t = t + self._position_encoding(H, W)
        t = self.transformer(t)
        t = t.permute(0, 2, 1).view(B, C, H, W)

        d3 = F.interpolate(t, scale_factor=2, mode='bilinear', align_corners=True)
        d3 = torch.cat([d3, e3], dim=1)
        d3 = F.relu(self.dec3_bn1(self.dec3_conv1(d3)))
        d3 = F.relu(self.dec3_bn2(self.dec3_conv2(d3)))

        d2 = F.interpolate(d3, scale_factor=2, mode='bilinear', align_corners=True)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = F.relu(self.dec2_bn1(self.dec2_conv1(d2)))
        d2 = F.relu(self.dec2_bn2(self.dec2_conv2(d2)))

        d1 = F.interpolate(d2, scale_factor=2, mode='bilinear', align_corners=True)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = F.relu(self.dec1_bn1(self.dec1_conv1(d1)))
        d1 = F.relu(self.dec1_bn2(self.dec1_conv2(d1)))

        return self.sigmoid(self.final_conv(d1))


def get_model(model_name):
    models = {
        "CNN": SegmentationCNN,
        "DeepLabV3+": DeepLabV3Plus,
        "Hybrid CNN-Transformer": HybridCNNTransformer,
    }
    return models[model_name]()


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
