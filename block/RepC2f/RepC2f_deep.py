import torch
import torch.nn as nn
from torch.nn import BatchNorm2d, Conv2d, SiLU

class RepConv(nn.Module):
    """可重参数化的卷积块"""
    def __init__(self, c1, c2, k=3, s=1, p=1):
        super().__init__()
        # 训练时的多分支结构
        self.conv1 = Conv2d(c1, c2, k, s, p, bias=False)
        self.conv2 = Conv2d(c1, c2, 1, s, 0, bias=False)
        self.bn = BatchNorm2d(c2)
        self.act = SiLU()

    def forward(self, x):
        if self.training:
            return self.act(self.bn(self.conv1(x) + self.conv2(x)))
        else:
            # 推理时融合为单一卷积
            fused_conv = self._fuse_branches()
            return self.act(fused_conv(x))

    def _fuse_branches(self):
        # 融合卷积和BN
        kernel, bias = self._get_equivalent_kernel_bias()
        fused_conv = Conv2d(
            self.conv1.weight.shape[1],
            self.conv1.weight.shape[0],
            kernel_size=self.conv1.kernel_size,
            stride=self.conv1.stride,
            padding=self.conv1.padding,
            bias=True
        )
        fused_conv.weight.data = kernel
        fused_conv.bias.data = bias
        return fused_conv

    def _get_equivalent_kernel_bias(self):
        # 计算等效卷积核和偏置
        kernel3x3, bias3x3 = self._fuse_conv_bn(self.conv1, self.bn)
        kernel1x1, bias1x1 = self._fuse_conv_bn(self.conv2, self.bn)
        return kernel3x3 + self._pad_1x1_to_3x3(kernel1x1), bias3x3 + bias1x1

    @staticmethod
    def _fuse_conv_bn(conv, bn):
        # 融合卷积和BN层
        kernel = conv.weight
        running_mean = bn.running_mean
        running_var = bn.running_var
        gamma = bn.weight
        beta = bn.bias
        eps = bn.eps
        std = (running_var + eps).sqrt()
        t = (gamma / std).reshape(-1, 1, 1, 1)
        return kernel * t, beta - running_mean * gamma / std

    @staticmethod
    def _pad_1x1_to_3x3(kernel1x1):
        # 将1x1卷积核padding为3x3
        return F.pad(kernel1x1, [1, 1, 1, 1])

class RepC2f(nn.Module):
    """带RepConv的C2f模块"""
    def __init__(self, c1, c2, n=1, shortcut=False):
        super().__init__()
        self.c = c2 // 2  # 中间通道数
        self.cv1 = RepConv(c1, 2 * self.c, 1, 1)
        self.cv2 = RepConv((2 + n) * self.c, c2, 1, 1)
        self.m = nn.ModuleList(RepConv(self.c, self.c, 3, 1) for _ in range(n))

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))