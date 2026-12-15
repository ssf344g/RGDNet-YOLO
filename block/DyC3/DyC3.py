import torch
import torch.nn as nn
import torch.nn.functional as F

class DynamicC3(nn.Module):
    def __init__(self, c1, c2, n=1, dynamic_types=['spatial','channel','kernel']):
        super().__init__()
        # 动态分支生成
        self.branches = nn.ModuleList([
            self._build_branch(c1, c2, t) for t in dynamic_types
        ])
        # 注意力权重生成
        self.att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c1, len(dynamic_types), 1),
            nn.Softmax(1)
        )
    
    def _build_branch(self, c1, c2, branch_type):
        if branch_type == 'spatial':
            return nn.Conv2d(c1, c2, 3, padding=1, groups=8)  # 空间分组卷积
        elif branch_type == 'channel':
            return nn.Sequential(  # 通道动态卷积
                nn.Conv2d(c1, c1//4, 1),
                nn.Conv2d(c1//4, c2, 3, padding=1)
            )
        else:  # kernel
            return nn.Conv2d(c1, c2, 5, padding=2)  # 大核分支

    def forward(self, x):
        weights = self.att(x).unsqueeze(-1).unsqueeze(-1)
        return sum(w * branch(x) for w, branch in zip(weights.unbind(1), self.branches))