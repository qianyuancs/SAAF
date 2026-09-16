"""Checkpoint-compatible TCL feature projections and detector variants."""
import torch
from torch import nn
from torch.nn import functional as F
from .backbone import PseudoStudentNet as OriginalPseudoStudentNet

class TCLNameEmbedding(nn.Module):
    def __init__(self, text_features, cond_dim):
        super().__init__()
        self.register_buffer("text_features", text_features.clone(), persistent=True)
        self.projection = nn.Linear(text_features.shape[1], cond_dim)

    def forward(self, class_ids_or_features):
        if torch.is_floating_point(class_ids_or_features):
            features = class_ids_or_features
        else:
            features = self.text_features[class_ids_or_features.long()]
        features = F.normalize(features.float(), dim=-1)
        return self.projection(features)


class TCLNameConditionedPseudoStudent(OriginalPseudoStudentNet):
    def __init__(self, text_features, num_classes, in_ch=9, base=48, cond_dim=64):
        super().__init__(num_classes=num_classes, in_ch=in_ch, base=base, cond_dim=cond_dim)
        if text_features.shape[0] != num_classes:
            raise ValueError(
                f"text table has {text_features.shape[0]} rows, expected {num_classes}"
            )
        self.source_emb = TCLNameEmbedding(text_features, cond_dim)
        self.target_emb = TCLNameEmbedding(text_features, cond_dim)

OriginalStudent = TCLNameConditionedPseudoStudent

class CaptionBlindStudent(OriginalStudent):
    """Architecture-matched detector without sample-specific caption semantics."""

    def forward(self, image, source_id, target_id):
        e1 = self.enc1(image)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))

        # Preserve the original architecture while removing caption information.
        src = torch.zeros_like(self.source_emb(source_id))
        tgt = torch.zeros_like(self.target_emb(target_id))
        tokens = torch.stack([src, tgt, tgt - src], dim=1)

        cond = self.cond_proj(
            torch.cat([src, tgt], dim=1)
        ).view(image.size(0), -1, 1, 1)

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
