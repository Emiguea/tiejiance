import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, List, Tuple
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.config import MODEL_CONFIG

try:
    import timm
    TIMM_AVAILABLE = True
except ImportError:
    TIMM_AVAILABLE = False
    print("[!] timm 库未安装，请运行: pip install timm>=0.6.0")


class SEAttention(nn.Module):
    def __init__(self, in_channels: int, reduction: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, in_channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class CBAMAttention(nn.Module):
    def __init__(self, in_channels: int, reduction: int = 16, kernel_size: int = 7):
        super().__init__()
        self.channel_attention = ChannelAttention(in_channels, reduction)
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.channel_attention(x) * x
        x = self.spatial_attention(x) * x
        return x


class ChannelAttention(nn.Module):
    def __init__(self, in_channels: int, reduction: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        return self.sigmoid(avg_out + max_out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv(x))


class AttentionGate(nn.Module):
    def __init__(self, in_channels: int, gating_channels: int, inter_channels: int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(gating_channels, inter_channels, 1, bias=False),
            nn.BatchNorm2d(inter_channels)
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(in_channels, inter_channels, 1, bias=False),
            nn.BatchNorm2d(inter_channels)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(inter_channels, 1, 1, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi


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


class ASPPWithAttention(nn.Module):
    def __init__(self, in_channels: int, atrous_rates: List[int], out_channels: int = 256):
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
        
        self.attention_gates = nn.ModuleList([
            AttentionGate(out_channels, out_channels, out_channels // 2)
            for _ in range(len(self.convs))
        ])
        
        self.channel_attention = ChannelAttention(len(self.convs) * out_channels)
        self.spatial_attention = SpatialAttention()

        self.project = nn.Sequential(
            nn.Conv2d(len(self.convs) * out_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Dropout(0.5)
        )
        
        self.gating_conv = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _res = []
        gating_signal = self.gating_conv(x)
        
        for i, conv in enumerate(self.convs):
            feat = conv(x)
            if feat.shape[-2:] != gating_signal.shape[-2:]:
                gating = F.interpolate(gating_signal, size=feat.shape[-2:], 
                                       mode='bilinear', align_corners=False)
            else:
                gating = gating_signal
            attended_feat = self.attention_gates[i](feat, gating)
            _res.append(attended_feat)
        
        res = torch.cat(_res, dim=1)
        
        res = self.channel_attention(res) * res
        res = self.spatial_attention(res) * res
        
        return self.project(res)


class PANetFPN(nn.Module):
    def __init__(
        self,
        in_channels_list: List[int],
        out_channels: int = 256,
        num_outs: int = 5
    ):
        super().__init__()
        self.num_outs = num_outs
        
        self.lateral_convs = nn.ModuleList()
        self.fpn_convs = nn.ModuleList()
        
        for in_channels in in_channels_list:
            l_conv = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU()
            )
            fpn_conv = nn.Sequential(
                nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU()
            )
            self.lateral_convs.append(l_conv)
            self.fpn_convs.append(fpn_conv)
        
        self.downsample_convs = nn.ModuleList()
        for _ in range(num_outs - len(in_channels_list)):
            ds_conv = nn.Sequential(
                nn.Conv2d(out_channels, out_channels, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU()
            )
            self.downsample_convs.append(ds_conv)
        
        self.panet_convs = nn.ModuleList()
        for _ in range(len(in_channels_list)):
            pan_conv = nn.Sequential(
                nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU()
            )
            self.panet_convs.append(pan_conv)
        
        self.attention_modules = nn.ModuleList([
            CBAMAttention(out_channels)
            for _ in range(num_outs)
        ])

    def forward(self, inputs: List[torch.Tensor]) -> List[torch.Tensor]:
        assert len(inputs) == len(self.lateral_convs)
        
        laterals = [
            lateral_conv(inputs[i])
            for i, lateral_conv in enumerate(self.lateral_convs)
        ]
        
        used_backbone_levels = len(laterals)
        for i in range(used_backbone_levels - 1, 0, -1):
            prev_shape = laterals[i - 1].shape[-2:]
            laterals[i - 1] = laterals[i - 1] + F.interpolate(
                laterals[i], size=prev_shape, mode='bilinear', align_corners=False
            )
        
        outs = [
            self.fpn_convs[i](laterals[i]) for i in range(used_backbone_levels)
        ]
        
        for i in range(self.num_outs - used_backbone_levels):
            if i == 0:
                outs.append(self.downsample_convs[i](outs[-1]))
            else:
                outs.append(self.downsample_convs[i](outs[-1]))
        
        for i in range(1, used_backbone_levels):
            outs[i] = outs[i] + F.interpolate(
                outs[i - 1], size=outs[i].shape[-2:], mode='bilinear', align_corners=False
            )
            outs[i] = self.panet_convs[i](outs[i])
        
        for i, attn in enumerate(self.attention_modules):
            outs[i] = attn(outs[i])
        
        return outs


class EfficientNetBackbone(nn.Module):
    def __init__(self, backbone_name: str = 'efficientnet_b4', pretrained: bool = True):
        super().__init__()
        if not TIMM_AVAILABLE:
            raise ImportError("timm 库未安装，请运行: pip install timm>=0.6.0")
        
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(1, 2, 3, 4)
        )
        
        self.feature_info = self.backbone.feature_info.channels()
        self.low_level_channels = self.feature_info[0]
        self.high_level_channels = self.feature_info[-1]
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        features = self.backbone(x)
        
        low_level_features = features[0]
        high_level_features = features[-1]
        multi_scale_features = features
        
        return low_level_features, high_level_features, multi_scale_features
    
    def get_feature_channels(self) -> List[int]:
        return self.feature_info


class ConvNeXtBackbone(nn.Module):
    def __init__(self, backbone_name: str = 'convnext_base', pretrained: bool = True):
        super().__init__()
        if not TIMM_AVAILABLE:
            raise ImportError("timm 库未安装，请运行: pip install timm>=0.6.0")
        
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(1, 2, 3, 4)
        )
        
        self.feature_info = self.backbone.feature_info.channels()
        self.low_level_channels = self.feature_info[0]
        self.high_level_channels = self.feature_info[-1]
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        features = self.backbone(x)
        
        low_level_features = features[0]
        high_level_features = features[-1]
        multi_scale_features = features
        
        return low_level_features, high_level_features, multi_scale_features
    
    def get_feature_channels(self) -> List[int]:
        return self.feature_info


class EnhancedDeepLabV3Plus(nn.Module):
    def __init__(
        self,
        num_classes: int = 2,
        backbone: str = 'efficientnet_b4',
        pretrained: bool = True,
        output_stride: int = 16,
        use_panet: bool = True,
        use_attention_aspp: bool = True
    ):
        super().__init__()
        
        self.use_panet = use_panet
        self.use_attention_aspp = use_attention_aspp
        
        if output_stride == 16:
            aspp_dilate = [6, 12, 18]
        elif output_stride == 8:
            aspp_dilate = [12, 24, 36]
        else:
            raise ValueError("output_stride 必须是 8 或 16")
        
        if backbone.startswith('efficientnet'):
            self.backbone = EfficientNetBackbone(backbone_name=backbone, pretrained=pretrained)
        elif backbone.startswith('convnext'):
            self.backbone = ConvNeXtBackbone(backbone_name=backbone, pretrained=pretrained)
        else:
            raise ValueError(f"不支持的 backbone: {backbone}")
        
        feature_channels = self.backbone.get_feature_channels()
        self.in_channels = feature_channels[-1]
        self.low_level_in_channels = feature_channels[0]
        
        if use_attention_aspp:
            self.aspp = ASPPWithAttention(self.in_channels, aspp_dilate)
        else:
            from models.deeplabv3_plus import ASPP
            self.aspp = ASPP(self.in_channels, aspp_dilate)
        
        self.low_level_attention = AttentionGate(
            self.low_level_in_channels, 256, self.low_level_in_channels // 2
        )
        
        self.decoder = nn.Sequential(
            nn.Conv2d(self.low_level_in_channels, 48, 1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU()
        )
        
        self.use_panet = use_panet
        if use_panet:
            self.panet = PANetFPN(
                in_channels_list=feature_channels,
                out_channels=256,
                num_outs=5
            )
            self.panet_fusion = nn.Sequential(
                nn.Conv2d(256 + 304, 256, 3, padding=1, bias=False),
                nn.BatchNorm2d(256),
                nn.ReLU(),
                nn.Dropout(0.5)
            )
        
        self.classifier = nn.Sequential(
            nn.Conv2d(256 if use_panet else 304, 256, 3, padding=1, bias=False),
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
        
        low_level_features, high_level_features, multi_scale_features = self.backbone(x)
        
        aspp_out = self.aspp(high_level_features)
        aspp_out = F.interpolate(
            aspp_out, 
            size=low_level_features.shape[-2:], 
            mode='bilinear', 
            align_corners=False
        )
        
        attended_low_level = self.low_level_attention(low_level_features, aspp_out)
        low_level_processed = self.decoder(attended_low_level)
        
        x = torch.cat([aspp_out, low_level_processed], dim=1)
        
        if self.use_panet:
            panet_features = self.panet(multi_scale_features)
            panet_feat = F.interpolate(
                panet_features[0], 
                size=x.shape[-2:], 
                mode='bilinear', 
                align_corners=False
            )
            for feat in panet_features[1:]:
                upsampled = F.interpolate(
                    feat, 
                    size=x.shape[-2:], 
                    mode='bilinear', 
                    align_corners=False
                )
                panet_feat = panet_feat + upsampled
            
            x = torch.cat([x, panet_feat], dim=1)
            x = self.panet_fusion(x)
        
        x = self.classifier(x)
        
        x = F.interpolate(x, size=input_shape, mode='bilinear', align_corners=False)
        
        return {'out': x}


def get_enhanced_deeplabv3_plus(
    num_classes: int = 2,
    backbone: str = 'efficientnet_b4',
    pretrained: bool = True,
    output_stride: int = 16,
    use_panet: bool = True,
    use_attention_aspp: bool = True
) -> EnhancedDeepLabV3Plus:
    model = EnhancedDeepLabV3Plus(
        num_classes=num_classes,
        backbone=backbone,
        pretrained=pretrained,
        output_stride=output_stride,
        use_panet=use_panet,
        use_attention_aspp=use_attention_aspp
    )
    return model


def load_pretrained_enhanced_model(
    model_path: str,
    num_classes: int = 2,
    backbone: str = 'efficientnet_b4',
    output_stride: int = 16,
    use_panet: bool = True,
    use_attention_aspp: bool = True,
    device: torch.device = None
) -> EnhancedDeepLabV3Plus:
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = get_enhanced_deeplabv3_plus(
        num_classes=num_classes,
        backbone=backbone,
        pretrained=False,
        output_stride=output_stride,
        use_panet=use_panet,
        use_attention_aspp=use_attention_aspp
    )
    
    checkpoint = torch.load(model_path, map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.to(device)
    model.eval()
    
    return model
