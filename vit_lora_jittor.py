import math
import jittor as jt
import jittor.nn as nn

from jimm import vit_base_patch16_224

class LoRA_QKV_JT(nn.Module):
    def __init__(self, qkv, dim, r):
        super().__init__()
        self.qkv = qkv  # 原始QKV线性层
        self.dim = dim
        self.r = r
        # LoRA参数
        self.lora_a_q = nn.Linear(dim, r, bias=False)
        self.lora_b_q = nn.Linear(r, dim, bias=False)
        self.lora_a_k = nn.Linear(dim, r, bias=False)
        self.lora_b_k = nn.Linear(r, dim, bias=False)
        self.lora_a_v = nn.Linear(dim, r, bias=False)
        self.lora_b_v = nn.Linear(r, dim, bias=False)
        self.reset_parameters()

    def reset_parameters(self):
        for m in [self.lora_a_q, self.lora_a_k, self.lora_a_v]:
            nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5))
        for m in [self.lora_b_q, self.lora_b_k, self.lora_b_v]:
            nn.init.constant_(m.weight, 0.0)

    def execute(self, x):
        qkv = self.qkv(x)
        # x: [B, N, C]
        new_q = self.lora_b_q(self.lora_a_q(x))
        new_k = self.lora_b_k(self.lora_a_k(x))
        new_v = self.lora_b_v(self.lora_a_v(x))
        qkv[:, :, :self.dim] += new_q
        qkv[:, :, self.dim:2*self.dim] += new_k
        qkv[:, :, 2*self.dim:] += new_v
        return qkv

class LoRA_ViT_JT(nn.Module):
    def __init__(self, vit_model, r=4, lora_layers=None):
        super().__init__()
        self.vit = vit_model
        self.r = r
        # 选择哪些层加LoRA
        if lora_layers is None:
            lora_layers = list(range(len(self.vit.blocks)))
        for i, blk in enumerate(self.vit.blocks):
            if i not in lora_layers:
                continue
            qkv = blk.attn.qkv
            dim = qkv.in_features
            blk.attn.qkv = LoRA_QKV_JT(qkv, dim, r)

    def execute(self, x):
        return self.vit(x)

# 用法示例
def build_lora_vit_jt(pretrained_path=None, num_classes=6, lora_rank=4):
    # 1. 构建ViT
    model = vit_base_patch16_224(pretrained=False, num_classes=num_classes)
    # 2. 加载预训练权重
    if pretrained_path is not None:
        model.load(pretrained_path)
    # 3. 注入LoRA
    lora_vit = LoRA_ViT_JT(model, r=lora_rank)
    return lora_vit

# 训练时
# model = build_lora_vit_jt('/path/to/vit_pretrained.pth', num_classes=6, lora_rank=4)
# output = model(images)

if __name__ == "__main__":
    # 测试构建和执行
    model = vit_base_patch16_224(pretrained=True, num_classes=6)
    # 2. 加载预训练权重
    lora_vit = LoRA_ViT_JT(model, r=4)
    print(lora_vit)
    
    


