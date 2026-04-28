import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from torchvision.models.segmentation.deeplabv3 import DeepLabV3
from torchvision.models.segmentation.fcn import FCNHead
from typing import Optional, Dict
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.config import MODEL_CONFIG


class ASPPConv(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, dilation: int):
        modules = [
            nn.Conv2d(in_channels, out_channels, 3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU()
        ]
        super().__init__(*modules)


class ASPPPooling(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = x.shape[-2:]
        for mod in self:
            x = mod(x)
        return F.interpolate(x, size=size, mode='bilinear', align_corners=False)


class ASPP(nn.Module):
    def __init__(self, in_channels: int, atrous_rates: list, out_channels: int = 256):
        super().__init__()
        modules = []
        modules.append(nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU()
        ))

        rates = tuple(atrous_rates)
        for rate in rates:
            modules.append(ASPPConv(in_channels, out_channels, rate))

        modules.append(ASPPPooling(in_channels, out_channels))

        self.convs = nn.ModuleList(modules)

        self.project = nn.Sequential(
            nn.Conv2d(len(self.convs) * out_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Dropout(0.5)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _res = []
        for conv in self.convs:
            _res.append(conv(x))
        res = torch.cat(_res, dim=1)
        return self.project(res)


class DeepLabHead(nn.Sequential):
    def __init__(self, in_channels: int, num_classes: int):
        super().__init__(
            ASPP(in_channels, [12, 24, 36]),
            nn.Conv2d(256, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, num_classes, 1)
        )


class DeepLabV3Plus(nn.Module):
    def __init__(
        self,
        num_classes: int = 2,
        backbone: str = 'resnet50',
        pretrained: bool = True,
        output_stride: int = 16
    ):
        super().__init__()
        
        if output_stride == 16:
            replace_stride_with_dilation = [False, False, True]
            aspp_dilate = [6, 12, 18]
        elif output_stride == 8:
            replace_stride_with_dilation = [False, True, True]
            aspp_dilate = [12, 24, 36]
        else:
            raise ValueError("output_stride 必须是 8 或 16")
        
        if backbone == 'resnet50':
            self.backbone = models.resnet50(pretrained=pretrained,
                                              replace_stride_with_dilation=replace_stride_with_dilation)
            self.in_channels = 2048
            self.low_level_in_channels = 256
        elif backbone == 'resnet101':
            self.backbone = models.resnet101(pretrained=pretrained,
                                               replace_stride_with_dilation=replace_stride_with_dilation)
            self.in_channels = 2048
            self.low_level_in_channels = 256
        else:
            raise ValueError(f"不支持的 backbone: {backbone}")
        
        self.aspp = ASPP(self.in_channels, aspp_dilate)
        
        self.decoder = nn.Sequential(
            nn.Conv2d(self.low_level_in_channels, 48, 1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU()
        )
        
        self.classifier = nn.Sequential(
            nn.Conv2d(304, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Conv2d(256, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Conv2d(256, num_classes, 1)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        input_shape = x.shape[-2:]
        
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)
        
        low_level_features = self.backbone.layer1(x)
        x = self.backbone.layer2(low_level_features)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)
        
        x = self.aspp(x)
        x = F.interpolate(x, size=low_level_features.shape[-2:], mode='bilinear', align_corners=False)
        
        low_level_features = self.decoder(low_level_features)
        
        x = torch.cat([x, low_level_features], dim=1)
        x = self.classifier(x)
        
        x = F.interpolate(x, size=input_shape, mode='bilinear', align_corners=False)
        
        return {'out': x}


def get_deeplabv3_plus(
    num_classes: int = 2,
    backbone: str = 'resnet50',
    pretrained: bool = True,
    output_stride: int = 16
) -> DeepLabV3Plus:
    model = DeepLabV3Plus(
        num_classes=num_classes,
        backbone=backbone,
        pretrained=pretrained,
        output_stride=output_stride
    )
    return model


def load_pretrained_model(
    model_path: str,
    num_classes: int = 2,
    backbone: str = 'resnet50',
    output_stride: int = 16,
    device: torch.device = None
) -> DeepLabV3Plus:
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = get_deeplabv3_plus(
        num_classes=num_classes,
        backbone=backbone,
        pretrained=False,
        output_stride=output_stride
    )
    
    checkpoint = torch.load(model_path, map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.to(device)
    model.eval()
    
    return model
