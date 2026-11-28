"""Pure-PyTorch detector and OCR model definitions for deterministic ONNX export."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal, cast

import torch
from torch import nn

from edgealpr_export.errors import CheckpointError
from edgealpr_export.types import ModelRole

ActivationName = Literal["relu", "silu"]
DEFAULT_LPRNET_NUM_CLASSES: int = 37

SUPPORTED_ARCHS: dict[ModelRole, frozenset[str]] = {
    "detector": frozenset({"yolox_tiny"}),
    "ocr": frozenset({"lprnet"}),
}


def _make_activation(act: ActivationName) -> nn.Module:
    if act == "relu":
        return nn.ReLU(inplace=True)
    if act == "silu":
        return nn.SiLU(inplace=True)
    raise CheckpointError(f"Unsupported activation {act!r}; expected 'relu' or 'silu'.")


class BaseConv(nn.Module):
    """Conv2d + BatchNorm2d + activation block."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        ksize: int,
        stride: int,
        groups: int = 1,
        act: ActivationName = "relu",
    ) -> None:
        super().__init__()
        pad = (ksize - 1) // 2
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=ksize,
            stride=stride,
            padding=pad,
            groups=groups,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels, eps=1e-3, momentum=0.03)
        self.act = _make_activation(act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.act(self.bn(self.conv(x)))
        return out


class Focus(nn.Module):
    """Space-to-depth 2x2 downsampling stem."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        ksize: int = 3,
        act: ActivationName = "relu",
    ) -> None:
        super().__init__()
        self.conv = BaseConv(in_channels * 4, out_channels, ksize, stride=1, act=act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        top_left = x[..., ::2, ::2]
        bot_left = x[..., 1::2, ::2]
        top_right = x[..., ::2, 1::2]
        bot_right = x[..., 1::2, 1::2]
        stacked = torch.cat((top_left, bot_left, top_right, bot_right), dim=1)
        out: torch.Tensor = self.conv(stacked)
        return out


class Bottleneck(nn.Module):
    """Standard residual bottleneck block."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        shortcut: bool = True,
        expansion: float = 0.5,
        act: ActivationName = "relu",
    ) -> None:
        super().__init__()
        hidden_channels = int(out_channels * expansion)
        self.conv1 = BaseConv(in_channels, hidden_channels, 1, stride=1, act=act)
        self.conv2 = BaseConv(hidden_channels, out_channels, 3, stride=1, act=act)
        self.use_add = shortcut and in_channels == out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y: torch.Tensor = self.conv2(self.conv1(x))
        if self.use_add:
            return x + y
        return y


class CSPLayer(nn.Module):
    """Cross-Stage Partial block with n bottlenecks."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        n: int = 1,
        shortcut: bool = True,
        expansion: float = 0.5,
        act: ActivationName = "relu",
    ) -> None:
        super().__init__()
        hidden_channels = int(out_channels * expansion)
        self.conv1 = BaseConv(in_channels, hidden_channels, 1, stride=1, act=act)
        self.conv2 = BaseConv(in_channels, hidden_channels, 1, stride=1, act=act)
        self.conv3 = BaseConv(2 * hidden_channels, out_channels, 1, stride=1, act=act)
        self.m = nn.Sequential(
            *[
                Bottleneck(hidden_channels, hidden_channels, shortcut, 1.0, act=act)
                for _ in range(n)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_1: torch.Tensor = self.m(self.conv1(x))
        x_2: torch.Tensor = self.conv2(x)
        out: torch.Tensor = self.conv3(torch.cat((x_1, x_2), dim=1))
        return out


class SPPBottleneck(nn.Module):
    """Spatial Pyramid Pooling layer."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_sizes: tuple[int, int, int] = (5, 9, 13),
        act: ActivationName = "relu",
    ) -> None:
        super().__init__()
        hidden_channels = in_channels // 2
        self.conv1 = BaseConv(in_channels, hidden_channels, 1, stride=1, act=act)
        self.m = nn.ModuleList(
            [nn.MaxPool2d(kernel_size=ks, stride=1, padding=ks // 2) for ks in kernel_sizes]
        )
        conv2_channels = hidden_channels * (len(kernel_sizes) + 1)
        self.conv2 = BaseConv(conv2_channels, out_channels, 1, stride=1, act=act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_reduced: torch.Tensor = self.conv1(x)
        pooled = [cast(torch.Tensor, pool(x_reduced)) for pool in self.m]
        out: torch.Tensor = self.conv2(torch.cat([x_reduced, *pooled], dim=1))
        return out


class CSPDarknet(nn.Module):
    """CSPDarknet backbone outputting stride 8/16/32 feature maps."""

    def __init__(
        self,
        depth: float,
        width: float,
        act: ActivationName = "relu",
    ) -> None:
        super().__init__()
        base_channels = int(width * 64)
        base_depth = max(round(depth * 3), 1)

        self.stem = Focus(3, base_channels, ksize=3, act=act)
        self.dark2 = nn.Sequential(
            BaseConv(base_channels, base_channels * 2, 3, 2, act=act),
            CSPLayer(base_channels * 2, base_channels * 2, n=base_depth, act=act),
        )
        self.dark3 = nn.Sequential(
            BaseConv(base_channels * 2, base_channels * 4, 3, 2, act=act),
            CSPLayer(base_channels * 4, base_channels * 4, n=base_depth * 3, act=act),
        )
        self.dark4 = nn.Sequential(
            BaseConv(base_channels * 4, base_channels * 8, 3, 2, act=act),
            CSPLayer(base_channels * 8, base_channels * 8, n=base_depth * 3, act=act),
        )
        self.dark5 = nn.Sequential(
            BaseConv(base_channels * 8, base_channels * 16, 3, 2, act=act),
            SPPBottleneck(base_channels * 16, base_channels * 16, act=act),
            CSPLayer(base_channels * 16, base_channels * 16, n=base_depth, shortcut=False, act=act),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.stem(x)
        x = self.dark2(x)
        dark3: torch.Tensor = self.dark3(x)
        dark4: torch.Tensor = self.dark4(dark3)
        dark5: torch.Tensor = self.dark5(dark4)
        return dark3, dark4, dark5


class YOLOPAFPN(nn.Module):
    """YOLOX Path Aggregation Feature Pyramid Network."""

    def __init__(
        self,
        depth: float = 0.33,
        width: float = 0.375,
        in_channels: tuple[int, int, int] = (256, 512, 1024),
        act: ActivationName = "relu",
    ) -> None:
        super().__init__()
        self.backbone = CSPDarknet(depth=depth, width=width, act=act)
        c3 = int(in_channels[0] * width)
        c4 = int(in_channels[1] * width)
        c5 = int(in_channels[2] * width)

        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")
        self.lateral_conv0 = BaseConv(c5, c4, 1, 1, act=act)
        self.C3_p4 = CSPLayer(c4 * 2, c4, round(3 * depth), shortcut=False, act=act)
        self.reduce_conv1 = BaseConv(c4, c3, 1, 1, act=act)
        self.C3_p3 = CSPLayer(c3 * 2, c3, round(3 * depth), shortcut=False, act=act)

        self.bu_conv2 = BaseConv(c3, c3, 3, 2, act=act)
        self.C3_n3 = CSPLayer(c3 * 2, c4, round(3 * depth), shortcut=False, act=act)
        self.bu_conv1 = BaseConv(c4, c4, 3, 2, act=act)
        self.C3_n4 = CSPLayer(c4 * 2, c5, round(3 * depth), shortcut=False, act=act)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feat0, feat1, feat2 = self.backbone(x)

        fpn_out0: torch.Tensor = self.lateral_conv0(feat2)
        f_out0 = torch.cat((self.upsample(fpn_out0), feat1), dim=1)
        f_out0 = self.C3_p4(f_out0)

        fpn_out1: torch.Tensor = self.reduce_conv1(f_out0)
        f_out1 = torch.cat((self.upsample(fpn_out1), feat0), dim=1)
        pan_out2: torch.Tensor = self.C3_p3(f_out1)

        p_out1: torch.Tensor = self.bu_conv2(pan_out2)
        p_out1 = torch.cat((p_out1, fpn_out1), dim=1)
        pan_out1: torch.Tensor = self.C3_n3(p_out1)

        p_out0: torch.Tensor = self.bu_conv1(pan_out1)
        p_out0 = torch.cat((p_out0, fpn_out0), dim=1)
        pan_out0: torch.Tensor = self.C3_n4(p_out0)

        return pan_out2, pan_out1, pan_out0


class YOLOXHead(nn.Module):
    """Anchor-free decoupled detection head emitting dense predictions without NMS."""

    def __init__(
        self,
        num_classes: int,
        width: float = 0.375,
        strides: tuple[int, int, int] = (8, 16, 32),
        in_channels: tuple[int, int, int] = (256, 512, 1024),
        act: ActivationName = "relu",
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.strides = strides
        mid_channels = int(256 * width)

        self.stems = nn.ModuleList()
        self.cls_convs = nn.ModuleList()
        self.reg_convs = nn.ModuleList()
        self.cls_preds = nn.ModuleList()
        self.reg_preds = nn.ModuleList()
        self.obj_preds = nn.ModuleList()

        for in_ch in in_channels:
            scaled_in = int(in_ch * width)
            self.stems.append(BaseConv(scaled_in, mid_channels, ksize=1, stride=1, act=act))
            self.cls_convs.append(
                nn.Sequential(
                    BaseConv(mid_channels, mid_channels, ksize=3, stride=1, act=act),
                    BaseConv(mid_channels, mid_channels, ksize=3, stride=1, act=act),
                )
            )
            self.reg_convs.append(
                nn.Sequential(
                    BaseConv(mid_channels, mid_channels, ksize=3, stride=1, act=act),
                    BaseConv(mid_channels, mid_channels, ksize=3, stride=1, act=act),
                )
            )
            self.cls_preds.append(nn.Conv2d(mid_channels, num_classes, kernel_size=1, stride=1))
            self.reg_preds.append(nn.Conv2d(mid_channels, 4, kernel_size=1, stride=1))
            self.obj_preds.append(nn.Conv2d(mid_channels, 1, kernel_size=1, stride=1))

    def forward(self, feats: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
        decoded_scales: list[torch.Tensor] = []
        for idx, feat in enumerate(feats):
            stem_out: torch.Tensor = self.stems[idx](feat)
            cls_feat: torch.Tensor = self.cls_convs[idx](stem_out)
            reg_feat: torch.Tensor = self.reg_convs[idx](stem_out)

            reg_raw: torch.Tensor = self.reg_preds[idx](reg_feat)
            obj_raw: torch.Tensor = self.obj_preds[idx](reg_feat)
            cls_raw: torch.Tensor = self.cls_preds[idx](cls_feat)

            batch_size, _, height, width = reg_raw.shape
            num_anchors = height * width
            stride = float(self.strides[idx])

            reg_flat = reg_raw.permute(0, 2, 3, 1).reshape(batch_size, num_anchors, 4)
            obj_flat = obj_raw.permute(0, 2, 3, 1).reshape(batch_size, num_anchors, 1)
            cls_flat = cls_raw.permute(0, 2, 3, 1).reshape(
                batch_size, num_anchors, self.num_classes
            )

            yv, xv = torch.meshgrid(
                torch.arange(height, dtype=reg_flat.dtype, device=reg_flat.device),
                torch.arange(width, dtype=reg_flat.dtype, device=reg_flat.device),
                indexing="ij",
            )
            grid = torch.stack((xv, yv), dim=2).reshape(1, num_anchors, 2)

            xy = (reg_flat[..., :2] + grid) * stride
            wh = torch.exp(torch.clamp(reg_flat[..., 2:4], min=-10.0, max=10.0)) * stride
            obj = torch.sigmoid(obj_flat)
            cls = torch.sigmoid(cls_flat)
            decoded_scales.append(torch.cat((xy, wh, obj, cls), dim=2))

        return torch.cat(decoded_scales, dim=1)


class YoloxTiny(nn.Module):
    """YOLOX-Tiny license-plate detector (NMS outside graph)."""

    def __init__(
        self,
        num_classes: int = 1,
        width: float = 0.375,
        depth: float = 0.33,
        act: ActivationName = "relu",
        strides: tuple[int, int, int] = (8, 16, 32),
    ) -> None:
        super().__init__()
        if num_classes < 1:
            raise CheckpointError(f"YoloxTiny num_classes must be >= 1, got {num_classes}")
        self.backbone = YOLOPAFPN(depth=depth, width=width, act=act)
        self.head = YOLOXHead(num_classes=num_classes, width=width, strides=strides, act=act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats: tuple[torch.Tensor, torch.Tensor, torch.Tensor] = self.backbone(x)
        out: torch.Tensor = self.head(feats)
        return out


class SmallBasicBlock(nn.Module):
    """LPRNet lightweight split-kernel residual block."""

    def __init__(self, ch_in: int, ch_out: int) -> None:
        super().__init__()
        mid = ch_out // 4
        self.block = nn.Sequential(
            nn.Conv2d(ch_in, mid, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, mid, kernel_size=(3, 1), padding=(1, 0)),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, mid, kernel_size=(1, 3), padding=(0, 1)),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, ch_out, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.block(x)
        return out


class LprNet(nn.Module):
    """STN-free pure-CNN CTC plate OCR network emitting [N, 18, num_classes] logits."""

    def __init__(
        self,
        num_classes: int = DEFAULT_LPRNET_NUM_CLASSES,
        dropout_rate: float = 0.0,
    ) -> None:
        super().__init__()
        if num_classes < 2:
            raise CheckpointError(f"LprNet num_classes must be >= 2, got {num_classes}")
        if not (0.0 <= dropout_rate < 1.0):
            raise CheckpointError(f"LprNet dropout_rate must be in [0.0, 1.0), got {dropout_rate}")

        self.conv0 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.pool0 = nn.MaxPool2d(kernel_size=3, stride=1, padding=1)
        self.ctx_pool1 = nn.AvgPool2d(kernel_size=(24, 9), stride=(24, 5))

        self.sbb1 = nn.Sequential(
            SmallBasicBlock(64, 128),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.sbb2 = nn.Sequential(
            SmallBasicBlock(128, 256),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.sbb3 = nn.Sequential(
            SmallBasicBlock(256, 256),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.ctx_pool2 = nn.AvgPool2d(kernel_size=(12, 13), stride=(12, 2))
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv_w = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=(1, 6), stride=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.dropout = nn.Dropout(p=dropout_rate)
        self.conv_h = nn.Sequential(
            nn.Conv2d(256, num_classes, kernel_size=(6, 1), stride=1),
            nn.BatchNorm2d(num_classes),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Conv2d(64 + 256 + num_classes, num_classes, kernel_size=1, stride=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0: torch.Tensor = self.pool0(self.conv0(x))
        f1: torch.Tensor = self.ctx_pool1(x0)

        x1: torch.Tensor = self.pool1(self.sbb1(x0))
        x2: torch.Tensor = self.sbb3(self.sbb2(x1))
        f2: torch.Tensor = self.ctx_pool2(x2)

        x3: torch.Tensor = self.conv_w(self.pool2(x2))
        f3: torch.Tensor = self.conv_h(self.dropout(x3))

        combined = torch.cat((f1, f2, f3), dim=1)
        logits_nchw: torch.Tensor = self.classifier(combined)
        return logits_nchw.squeeze(2).permute(0, 2, 1)


def _require_int(config: Mapping[str, object], key: str, default: int) -> int:
    raw = config.get(key, default)
    if not isinstance(raw, int) or isinstance(raw, bool):
        raise CheckpointError(f"arch_config.{key} must be an integer, got {raw!r}")
    return raw


def _require_float(config: Mapping[str, object], key: str, default: float) -> float:
    raw = config.get(key, default)
    if not isinstance(raw, int | float) or isinstance(raw, bool):
        raise CheckpointError(f"arch_config.{key} must be numeric, got {raw!r}")
    return float(raw)


def build_model(role: ModelRole, arch: str, arch_config: Mapping[str, object]) -> nn.Module:
    """Instantiate a supported PyTorch model for the requested role and architecture."""
    supported = SUPPORTED_ARCHS.get(role)
    if supported is None:
        raise CheckpointError(f"Unsupported role {role!r}.")
    if arch not in supported:
        allowed = ", ".join(sorted(supported))
        raise CheckpointError(
            f"Unsupported architecture {arch!r} for role {role!r}; supported: {allowed}."
        )

    if arch == "yolox_tiny":
        num_classes = _require_int(arch_config, "num_classes", 1)
        width = _require_float(arch_config, "width", 0.375)
        depth = _require_float(arch_config, "depth", 0.33)
        act_raw = arch_config.get("act", "relu")
        if act_raw not in ("relu", "silu"):
            raise CheckpointError(f"arch_config.act must be 'relu' or 'silu', got {act_raw!r}")
        act_val: ActivationName = "relu" if act_raw == "relu" else "silu"
        return YoloxTiny(num_classes=num_classes, width=width, depth=depth, act=act_val)

    if arch == "lprnet":
        num_classes = _require_int(arch_config, "num_classes", DEFAULT_LPRNET_NUM_CLASSES)
        dropout_rate = _require_float(arch_config, "dropout_rate", 0.0)
        return LprNet(num_classes=num_classes, dropout_rate=dropout_rate)

    raise CheckpointError(f"Unsupported architecture {arch!r}.")
