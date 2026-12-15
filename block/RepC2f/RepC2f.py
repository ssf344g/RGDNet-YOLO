# import torch
# import torch.nn as nn
# import torch.nn.functional as F

# @module_register.register_module()
# class RepC2f(BaseModule):
#     """Faster Implementation of CSP Bottleneck with 2 convolutions."""

#     def __init__(self, in_channels, out_channels, stride=True, e=2.0, block_nums = 1, g = 1, deploy=False, use_relu6=False):
#         """Initialize CSP bottleneck layer with two convolutions with arguments ch_in, ch_out, number, shortcut, groups,
#         expansion.
#         """
#         super().__init__()
#         if use_relu6:
#             self._activation = nn.ReLU6()
#         else:
#             self._activation = nn.ReLU()
#         self.c = int(out_channels * e)  # hidden channels
#         self.cv1 = build_module("ConvBNRelu", in_channels, 2 * self.c, 3,
#                                           2 if stride else 1, 1, activation=False)
#         self.cv2 = build_module("ConvBNRelu", (2 + block_nums) * self.c, out_channels, 1, activation=False) # optional act=FReLU
#         self.m = nn.ModuleList(QARepBlock(self.c, self.c, stride=False, use_relu6=use_relu6) for _ in range(block_nums))

#     def forward(self, x):
#         """Forward pass through C2f layer."""
#         y = list(self._activation(self.cv1(x)).chunk(2, 1))
#         y.extend(m(y[-1]) for m in self.m) # this may cause huge memory cost, only feature map at last stage can be used
#         return self._activation(self.cv2(torch.cat(y, 1)))

#     def forward_split(self, x):
#         """Forward pass using split() instead of chunk()."""
#         y = list(self.cv1(x).split((self.c, self.c), 1))
#         y.extend(m(y[-1]) for m in self.m)
#         return self.cv2(torch.cat(y, 1))


import torch
import torch.nn as nn
from ultralytics.nn.modules import BaseConv, C2f

class RepVGGBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.conv2 = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU()
        self.stride = stride

    def forward(self, x):
        if self.stride == 2:
            x = self.act(self.bn(self.conv1(x))) + self.act(self.bn(self.conv2(x)))
        else:
            identity = x
            x = self.act(self.bn(self.conv1(x)))
            x = x + self.act(self.bn(self.conv2(identity)))
        return x

class RepC2f(C2f):
    def __init__(self, c1, c2, n=1, shortcut=False, e=0.5):
        super().__init__(c1, c2, n, shortcut, e)
        # 替换C2f中的Bottleneck为RepVGGBlock
        self.m = nn.Sequential(*[RepVGGBlock(self.c, self.c) for _ in range(n)])