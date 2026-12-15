import torch
import torch.nn as nn
from ultralytics.nn.modules.block import Conv

class DR_SPPF(nn.Module):
    def __init__(self, c1, c2, k=None, width_mult=1.0):
        super().__init__()
        # 应用宽度乘数（width=0.25时自动缩放通道数）
        c1 = max(round(c1 * width_mult), 1)  # 确保至少1通道
        c2 = max(round(c2 * width_mult), 1)
        
        # 参数处理（保持原有逻辑）
        if isinstance(c2, list):
            if len(c2) >= 2:
                k = c2[1] if isinstance(c2[1], (list, tuple)) else [c2[1]]
                c2 = c2[0]
            else:
                k = [3, 5, 7]  # 默认值
        
        # 确保k是列表形式
        k = [3, 5, 7] if k is None else ([k] if isinstance(k, int) else k)
        
        # 计算中间通道数（应用宽度乘数后）
        c_ = max(round((c1 // 2) * width_mult), 1)
        
        # 网络结构
        self.cv1 = Conv(c1, c_, 1)
        self.cv2 = Conv(c_ * (len(k) + 1), c2, 1)
        
        # 注意力机制（保持原有结构）
        self.att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c_, len(k), 1),
            nn.Sigmoid()
        )
        
        # 池化层
        self.pools = nn.ModuleList([
            nn.MaxPool2d(kernel_size=ki, stride=1, padding=ki//2)
            for ki in k
        ])

    def forward(self, x):
        # 前向传播（保持原有逻辑）
        x = self.cv1(x)
        att_weights = self.att(x)
        pooled = [pool(x) for pool in self.pools]
        weighted = [att_weights[:, i:i+1] * p for i, p in enumerate(pooled)]
        return self.cv2(torch.cat([x] + weighted, dim=1))