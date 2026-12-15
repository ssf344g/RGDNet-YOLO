import torch
import torch.nn as nn
from ultralytics.nn.modules import BaseConv, Conv, Bottleneck, SPPF
from ultralytics.utils.torch_utils import fuse_conv_and_bn

class QARepBlock(nn.Module):
    """
    Quadratic Attention enhanced RepVGG Block
    训练时多分支增强特征提取，推理时融合为单路径
    """
    def __init__(self, in_channels, out_channels, stride=1, use_relu6=False):
        super().__init__()
        self.stride = stride
        self.use_relu6 = use_relu6
        self.act = nn.ReLU6() if use_relu6 else nn.SiLU()

        # 训练时多分支结构
        self.conv3x3 = Conv(in_channels, out_channels, 3, stride, 1, groups=1)
        self.conv1x1 = Conv(in_channels, out_channels, 1, stride, 0)
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        if self.stride == 2:
            return self.act(self.bn(self.conv3x3(x) + self.conv1x1(x)))
        else:
            return self.act(self.bn(self.conv3x3(x) + self.conv1x1(x) + x))

    def fuse(self):
        """将训练分支融合为推理时的单个3x3卷积"""
        fused_conv = fuse_conv_and_bn(self.conv3x3, self.bn)
        if self.stride == 1:
            fused_conv.weight.data += self.conv1x1.weight.data
        return fused_conv

class RepC2f(nn.Module):
    """
    YOLOv8兼容版RepC2f模块
    特征：
    1. 集成RepVGG训练时多分支+推理时融合
    2. 继承C2f的跨阶段特征融合
    3. 支持通道数缩放和深度缩放
    """
    def __init__(
        self, 
        c1,              # 输入通道数
        c2,              # 输出通道数
        n=1,             # RepBlock重复次数
        e=0.5,           # 扩展比例
        g=1,             # 分组数
        deploy=False,    # 是否部署模式（融合卷积）
        use_relu6=False  # 使用ReLU6激活
    ):
        super().__init__()
        self.c = int(c2 * e)  # 隐藏层通道数
        self.cv1 = BaseConv(c1, 2*self.c, 3, 2 if (n > 1 or self.c != c2) else 1, 1, activate=False)
        self.cv2 = BaseConv((2 + n) * self.c, c2, 1, activate=False)
        
        # 构建RepVGG Block链
        self.m = nn.Sequential(
            *[QARepBlock(self.c, self.c, stride=False, use_relu6=use_relu6) for _ in range(n)]
        )
        self.act = nn.SiLU() if not use_relu6 else nn.ReLU6()

    def forward(self, x):
        """标准前向传播"""
        y = self.cv1(x)
        y = self.act(y)
        y1, y2 = y.chunk(2, dim=1)  # 分割特征图
        
        # 特征增强路径
        y_list = [y1]
        y_list.extend(self.m[i](y_list[-1]) for i in range(len(self.m)))
        
        # 跨阶段特征融合
        y = torch.cat([y2] + y_list, dim=1)
        return self.cv2(y)

    def fuse(self):
        """部署时融合所有卷积层"""
        # 融合cv1
        fused_cv1 = fuse_conv_and_bn(self.cv1.conv, self.cv1.bn)
        self.cv1 = nn.Sequential(fused_cv1, self.act)
        
        # 融合cv2
        fused_cv2 = fuse_conv_and_bn(self.cv2.conv, self.cv2.bn)
        self.cv2 = nn.Sequential(fused_cv2)
        
        # 融合RepBlock链
        fused_m = []
        for block in self.m:
            fused_block = block.fuse()
            fused_m.append(fused_block)
        self.m = nn.Sequential(*fused_m)

# 注册到YOLOv8模块库
@module_register.register_module()
class YOLOv8RepC2f(RepC2f):
    """YOLOv8配置文件专用包装类"""
    def __init__(self, c1, c2, n=1, shortcut=False, e=0.5):
        super().__init__(c1, c2, n=n, e=e)