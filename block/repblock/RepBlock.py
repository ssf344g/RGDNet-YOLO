import torch
import torch.nn as nn

class RepBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        
        # 训练时的多分支结构
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        self.conv2 = nn.Conv2d(in_channels, out_channels, 1, stride, 0, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU()
        
    def forward(self, x):
        if self.training:
            # 训练时使用多分支
            return self.act(self.bn(self.conv1(x) + self.conv2(x)))
        else:
            # 推理时重参数化为单一卷积
            fused_conv = self._fuse_branches()
            return self.act(fused_conv(x))
    
    def _fuse_branches(self):
        # 将两个卷积分支融合为一个
        fused_kernel, fused_bias = self._get_equivalent_kernel_bias()
        fused_conv = nn.Conv2d(self.in_channels, self.out_channels, 
                              self.kernel_size, self.stride, 
                              self.padding, bias=True)
        fused_conv.weight.data = fused_kernel
        fused_conv.bias.data = fused_bias
        return fused_conv
    
    def _get_equivalent_kernel_bias(self):
        # 计算等效的kernel和bias
        kernel3x3, bias3x3 = self._fuse_conv_bn(self.conv1, self.bn)
        kernel1x1, bias1x1 = self._fuse_conv_bn(self.conv2, self.bn)
        
        # 将1x1卷积padding为3x3
        kernel1x1 = self._pad_1x1_to_3x3(kernel1x1)
        
        return kernel3x3 + kernel1x1, bias3x3 + bias1x1
    
    def _fuse_conv_bn(self, conv, bn):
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
    
    def _pad_1x1_to_3x3(self, kernel1x1):
        # 将1x1卷积核padding为3x3
        if kernel1x1 is None:
            return 0
        else:
            return torch.nn.functional.pad(kernel1x1, [1, 1, 1, 1])
        

# from .repblock import RepBlock  # 假设RepBlock保存在repblock.py中,在block.py中

# class C2f(nn.Module):
#     """替换原有的C2f模块，使用RepBlock作为基础模块"""
#     def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
#         super().__init__()
#         self.c = int(c2 * e)  # hidden channels
#         self.cv1 = Conv(c1, 2 * self.c, 1, 1)
#         self.cv2 = Conv((2 + n) * self.c, c2, 1)  # optional act=FReLU(c2)
#         # 使用RepBlock替换原有的Bottleneck
#         self.m = nn.ModuleList(RepBlock(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))