# import torch
# import torch.nn as nn

# def autopad(k, p=None, d=1):
#     """自动计算填充值以保持卷积后特征图尺寸不变"""
#     if d > 1:
#         k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]
#     if p is None:
#         p = k // 2 if isinstance(k, int) else [x // 2 for x in k]
#     return p

# class Bottleneck(nn.Module):
#     """适配YOLOv8的Bottleneck结构"""
#     def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
#         super().__init__()
#         c_ = int(c2 * e)
#         self.cv1 = nn.Conv2d(c1, c_, k[0], 1, padding=autopad(k[0]), groups=g, bias=False)
#         self.cv2 = nn.Conv2d(c_, c2, k[1], 1, padding=autopad(k[1]), groups=g, bias=False)
#         self.add = shortcut and c1 == c2
#         self.bn = nn.BatchNorm2d(c2)
#         self.act = nn.SiLU()

#     def forward(self, x):
#         return self.act(self.bn(self.cv2(self.cv1(x)) + x if self.add else self.cv2(self.cv1(x))))

# class ODConv(nn.Module):
#     """Omni-Dimensional Dynamic Convolution"""

#     def __init__(self, c1, c2, k=1, s=1, p=None, g=1):
#         # 修改建议：
#         self.conv = nn.ModuleList([
#             nn.Conv2d(c1, c2, k, s, autopad(k, p), groups=max(1, c1//8), bias=False)  # 增加分组数
#             for _ in range(4)  # 可减少到3个以降低计算量
#         ])
#         self.att = nn.Sequential(
#             nn.AdaptiveAvgPool2d(1),
#             nn.Conv2d(c1, 4, 1, bias=False),  # 移除偏置
#             nn.Hardswish()  # 替换Sigmoid增强非线性
#         )
#         self.bn = nn.BatchNorm2d(c2)
#         self.act = nn.SiLU()

#     def forward(self, x):
#         # 生成注意力权重 [B,4,1,1]
#         att_weights = self.att(x)  # shape: [B,4,1,1]
        
#         # 正确计算加权和
#         weighted_convs = []
#         for i in range(4):
#             # 获取第i个注意力权重 [B,1,1,1]
#             w = att_weights[:, i:i+1]  # shape: [B,1,1,1]
#             # 获取第i个卷积结果 [B,C,H,W]
#             conv_result = self.conv[i](x)  # shape: [B,C,H,W]
#             # 加权 [B,C,H,W] * [B,1,1,1] = [B,C,H,W]
#             weighted_convs.append(w * conv_result)
        
#         # 求和并应用BN和激活
#         out = sum(weighted_convs)
#         return self.act(self.bn(out))

# class C3k2_OD(nn.Module):
#     """YOLOv8兼容的C3k2_OD模块"""
#     def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
#         super().__init__()
#         c_ = int(c2 * e)
#         self.cv1 = ODConv(c1, c_)
#         self.cv2 = ODConv(c1, c_)
#         self.m = nn.Sequential(*[Bottleneck(c_, c_, shortcut, g, k=(3, 3), e=1.0) for _ in range(n)])
#         self.cv3 = nn.Conv2d(2 * c_, c2, 1) if c_ != c2 else nn.Identity()

#     def forward(self, x):
#         return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), dim=1))




import torch
import torch.nn as nn


def autopad(k, p=None, d=1):
    """自动计算填充值以保持卷积后特征图尺寸不变"""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]
    return p

class Bottleneck(nn.Module):
    """适配YOLOv8的Bottleneck结构"""
    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = nn.Conv2d(c1, c_, k[0], 1, padding=autopad(k[0]), groups=g, bias=False)
        self.cv2 = nn.Conv2d(c_, c2, k[1], 1, padding=autopad(k[1]), groups=g, bias=False)
        self.add = shortcut and c1 == c2
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.bn(self.cv2(self.cv1(x)) + x if self.add else self.cv2(self.cv1(x))))

class ODConv(nn.Module):
    """Omni-Dimensional Dynamic Convolution"""
    def __init__(self, c1, c2, k=1, s=1, p=None, g=1):
        super().__init__()
        self.conv = nn.ModuleList([
            nn.Conv2d(c1, c2, k, s, autopad(k, p), groups=g, bias=False)
            for _ in range(4)
        ])
        self.att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c1, 4, 1),
            nn.Sigmoid()
        )
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU()



    def forward(self, x):
        # 生成注意力权重 [B,4,1,1]
        att_weights = self.att(x)  # shape: [B,4,1,1]
        
        # 正确计算加权和
        weighted_convs = []
        for i in range(4):
            # 获取第i个注意力权重 [B,1,1,1]
            w = att_weights[:, i:i+1]  # shape: [B,1,1,1]
            # 获取第i个卷积结果 [B,C,H,W]
            conv_result = self.conv[i](x)  # shape: [B,C,H,W]
            # 加权 [B,C,H,W] * [B,1,1,1] = [B,C,H,W]
            weighted_convs.append(w * conv_result)
        
        # 求和并应用BN和激活
        out = sum(weighted_convs)
        return self.act(self.bn(out))

# class C3k2_OD(nn.Module):
#     """YOLOv8兼容的C3k2_OD模块"""
#     def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
#         super().__init__()
#         c_ = int(c2 * e)
#         self.cv1 = ODConv(c1, c_)
#         self.cv2 = ODConv(c1, c_)
#         self.m = nn.Sequential(*[Bottleneck(c_, c_, shortcut, g, k=(3, 3), e=1.0) for _ in range(n)])
#         self.cv3 = nn.Conv2d(2 * c_, c2, 1) if c_ != c2 else nn.Identity()

#     def forward(self, x):
#         return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), dim=1))
class C3k2_OD(nn.Module):
    """YOLOv8兼容的C3k2_OD模块"""
    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5, drop_rate=0.1):
        super().__init__()
        c_ = int(c2 * e)
        
        # 添加Dropout正则化
        self.cv1 = nn.Sequential(
            ODConv(c1, c_),
            nn.Dropout2d(drop_rate)  # 空间Dropout
        )
        
        self.cv2 = nn.Sequential(
            ODConv(c1, c_),
            nn.Dropout2d(drop_rate)  # 空间Dropout
        )
        
        # 在Bottleneck序列中也添加Dropout
        self.m = nn.Sequential(*[
            nn.Sequential(
                Bottleneck(c_, c_, shortcut, g, k=(3, 3), e=1.0),
                nn.Dropout2d(drop_rate * 0.5)  # 较小的Dropout率
            ) for _ in range(n)
        ])
        
        self.cv3 = nn.Sequential(
            nn.Conv2d(2 * c_, c2, 1),
            nn.Dropout2d(drop_rate)  # 输出层也添加Dropout
        ) if c_ != c2 else nn.Identity()

    def forward(self, x):
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), dim=1))






    # def __init__(self, c1, c2, k=1, s=1, p=None, g=1):
    #     super().__init__()
    #     self.conv = nn.ModuleList([
    #         nn.Conv2d(c1, c2, k, s, autopad(k, p), groups=g, bias=False)
    #         for _ in range(4)
    #     ])
    #     self.att = nn.Sequential(
    #         nn.AdaptiveAvgPool2d(1),
    #         nn.Conv2d(c1, 4, 1),
    #         nn.Sigmoid()
    #     )



    # def __init__(self, c1, c2, k=1, s=1, p=None, g=1):
    #     super().__init__()
    #     self.conv = nn.ModuleList([
    #         nn.Conv2d(c1, c2, k, s, autopad(k, p), groups=g, bias=False)
    #         for _ in range(4)
    #     ])
    #     self.att = nn.Sequential(
    #         nn.AdaptiveAvgPool2d(1),
    #         nn.Conv2d(c1, 4, 1),
    #         nn.Sigmoid()
    #     )