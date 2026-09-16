import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class UpBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.conv = ConvBlock(in_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class SemanticCrossAttention(nn.Module):
    def __init__(self, feat_ch, token_ch, attn_dim=None, gate_init=0.10):
        super().__init__()
        attn_dim = attn_dim or min(128, feat_ch)
        self.q = nn.Conv2d(feat_ch, attn_dim, 1, bias=False)
        self.k = nn.Linear(token_ch, attn_dim, bias=False)
        self.v = nn.Linear(token_ch, feat_ch, bias=False)
        self.out = nn.Sequential(nn.Conv2d(feat_ch, feat_ch, 1, bias=False), nn.BatchNorm2d(feat_ch))
        self.gate = nn.Parameter(torch.tensor(float(gate_init)))

    def forward(self, feat, tokens):
        b, c, h, w = feat.shape
        q = self.q(feat).flatten(2).transpose(1, 2)
        k = self.k(tokens)
        v = self.v(tokens)
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        attn = torch.softmax(torch.matmul(q, k.transpose(1, 2)) / math.sqrt(q.size(-1)), dim=-1)
        ctx = torch.matmul(attn, v).transpose(1, 2).reshape(b, c, h, w)
        return feat + self.gate * self.out(ctx)


class MaskSemanticRefineHead(nn.Module):
    def __init__(self, feat_ch, token_ch):
        super().__init__()
        self.mask_proj = nn.Conv2d(1, feat_ch, 3, padding=1, bias=False)
        self.fuse = ConvBlock(feat_ch * 3 + 1, feat_ch)
        self.cross = SemanticCrossAttention(feat_ch, token_ch, gate_init=0.12)
        self.delta = nn.Conv2d(feat_ch, 1, 1)
        self.scale = nn.Parameter(torch.tensor(0.15))

    def forward(self, feat, coarse_logit, tokens):
        p = torch.sigmoid(coarse_logit).detach()
        mask_feat = feat * p
        inv_feat = feat * (1.0 - p)
        x = torch.cat([feat, mask_feat, inv_feat, p], dim=1)
        x = self.fuse(x)
        x = self.cross(x, tokens)
        return coarse_logit + self.scale * self.delta(x)


class PseudoStudentNet(nn.Module):
    def __init__(self, num_classes, in_ch=9, base=48, cond_dim=64):
        super().__init__()
        self.num_classes = int(num_classes)
        self.source_emb = nn.Embedding(num_classes, cond_dim)
        self.target_emb = nn.Embedding(num_classes, cond_dim)

        self.enc1 = ConvBlock(in_ch, base)
        self.enc2 = ConvBlock(base, base * 2)
        self.enc3 = ConvBlock(base * 2, base * 4)
        self.pool = nn.MaxPool2d(2)

        self.cond_proj = nn.Sequential(
            nn.Linear(cond_dim * 2, base * 4),
            nn.ReLU(inplace=True),
            nn.Linear(base * 4, base * 4),
        )

        self.cross_bottleneck = SemanticCrossAttention(base * 4, cond_dim, gate_init=0.15)
        self.cross_decoder = SemanticCrossAttention(base, cond_dim, gate_init=0.10)

        self.up2 = UpBlock(base * 4, base * 2, base * 2)
        self.up1 = UpBlock(base * 2, base, base)

        self.coarse_head = nn.Conv2d(base, 1, 1)
        self.refine_head = MaskSemanticRefineHead(base, cond_dim)
        self.sem1_head = nn.Conv2d(base, num_classes, 1)
        self.sem2_head = nn.Conv2d(base, num_classes, 1)

    def forward(self, image, source_id, target_id):
        e1 = self.enc1(image)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))

        src = self.source_emb(source_id)
        tgt = self.target_emb(target_id)
        tokens = torch.stack([src, tgt, tgt - src], dim=1)

        cond = self.cond_proj(torch.cat([src, tgt], dim=1)).view(image.size(0), -1, 1, 1)
        e3 = self.cross_bottleneck(e3 + cond, tokens)

        d2 = self.up2(e3, e2)
        d1 = self.up1(d2, e1)
        d1 = self.cross_decoder(d1, tokens)

        coarse = self.coarse_head(d1)
        refined = self.refine_head(d1, coarse, tokens)

        return {
            "binary": refined,
            "coarse_binary": coarse,
            "sem1": self.sem1_head(d1),
            "sem2": self.sem2_head(d1),
        }
