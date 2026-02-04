import torch
import torch.nn as nn

class FastKANConv2d(nn.Module):
    """
    Height-Aware KAN Conv2d
    针对 4080 显卡优化，利用 3x3 感受野引入空间与高度（Channel-Z）的非线性交互
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, groups=1, grid_size=4):
        super(FastKANConv2d, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.groups = groups
        self.grid_size = grid_size

        # 1. 基础线性映射 (Base Weight)
        self.base_conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, groups=groups, bias=False)

        # 2. 样条非线性映射 (Spline Weight) - 核心魔改点
        # grid_size=4 平衡了显存和拟合能力
        self.spline_conv = nn.Conv2d(in_channels, out_channels * grid_size, kernel_size, stride, padding, groups=groups, bias=False)

        # 激活与归一化
        self.base_activation = nn.SiLU()
        self.layer_norm = nn.InstanceNorm2d(out_channels, affine=False)

        self._init_weights()

    def _init_weights(self):
        nn.init.kaiming_uniform_(self.base_conv.weight, nonlinearity='linear')
        nn.init.normal_(self.spline_conv.weight, mean=0.0, std=0.02)

    def forward(self, x):
        # 基础路径
        base_output = self.base_conv(self.base_activation(x))

        # KAN 样条路径
        spline_raw = self.spline_conv(x)

        # 聚合样条特征
        # [B, C*Grid, H, W] -> [B, C, Grid, H, W] -> [B, C, H, W]
        b, c_grid, h, w = spline_raw.shape
        spline_out = spline_raw.view(b, self.out_channels, self.grid_size, h, w)
        spline_output = spline_out.sum(dim=2)

        # 融合输出
        output = base_output + self.layer_norm(spline_output)

        return output