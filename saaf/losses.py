"""Full-map objective extracted from the final asymdice trainer."""
import torch
from torch.nn import functional as F
_ASYM_POS_WEIGHT = 0.35
_ASYM_NEG_WEIGHT = 0.65
_ASYM_DICE_WEIGHT = 0.5

def _teacher_mask(score, logits, threshold):
    if score.dim() == 4:
        score = score[:, 0]
    if score.dim() != 3:
        raise ValueError(f"teacher score must be BHW, got {tuple(score.shape)}")
    score = score.float()
    if not torch.isfinite(score).all():
        raise FloatingPointError("non-finite SPAT teacher score")
    if score.shape[-2:] != logits.shape[-2:]:
        score = F.interpolate(
            score[:, None], size=logits.shape[-2:],
            mode="bilinear", align_corners=False
        )[:, 0]
    score = score.clamp(0.0, 1.0)
    return score, (score >= threshold).float()


def fullmap_balanced_bce(logits, score, threshold=0.25):
    z = logits[:, 0].float()
    score, target = _teacher_mask(score, logits, threshold)

    raw = F.softplus(-z) * target + F.softplus(z) * (1.0 - target)
    pos = target
    neg = 1.0 - target

    pos_n = pos.flatten(1).sum(1)
    neg_n = neg.flatten(1).sum(1)
    pos_loss = (raw * pos).flatten(1).sum(1) / pos_n.clamp_min(1.0)
    neg_loss = (raw * neg).flatten(1).sum(1) / neg_n.clamp_min(1.0)

    has_pos = pos_n > 0
    has_neg = neg_n > 0
    sample_loss = torch.where(
        has_pos & has_neg,
        (_ASYM_POS_WEIGHT * pos_loss + _ASYM_NEG_WEIGHT * neg_loss),
        torch.where(has_pos, pos_loss, neg_loss),
    )
    return sample_loss.mean(), target, score


def foreground_semantic_ce(logits, class_id, foreground, weight=None):
    if foreground.shape[-2:] != logits.shape[-2:]:
        foreground = F.interpolate(
            foreground[:, None], size=logits.shape[-2:], mode="nearest"
        )[:, 0]

    target = class_id.long()[:, None, None].expand(
        -1, logits.shape[-2], logits.shape[-1]
    )
    raw = F.cross_entropy(
        logits.float(), target, weight=weight, reduction="none"
    )
    pixels = foreground.float()
    count = pixels.flatten(1).sum(1)
    per_sample = (raw * pixels).flatten(1).sum(1) / count.clamp_min(1.0)
    valid = count > 0
    return per_sample[valid].mean() if valid.any() else logits.sum() * 0.0


def soft_dice_loss_from_logits(logits, target, eps=1e-6):
    prob = torch.sigmoid(logits[:, 0] if logits.dim() == 4 else logits)
    target = target.float()
    dims = tuple(range(1, prob.dim()))
    inter = (prob * target).sum(dim=dims)
    denom = prob.sum(dim=dims) + target.sum(dim=dims)
    valid = target.sum(dim=dims) > 0
    if not valid.any():
        return prob.new_zeros(())
    dice = (2.0 * inter[valid] + eps) / (denom[valid] + eps)
    return 1.0 - dice.mean()


def run_epoch_unified2loss(
    model, loader, optimizer, scaler, device,
    args, class_weight, epoch, train=True
):
    model.train(train)
    total = {"loss": 0.0, "map": 0.0, "sem": 0.0,
             "fg_ratio": 0.0, "score_mean": 0.0}
    count = 0
    threshold = float(getattr(args, "teacher_threshold", 0.25))

    for step, batch in enumerate(loader, 1):
        image = batch["image"].to(device, non_blocking=True)
        source_id = batch["source_id"].to(device, non_blocking=True)
        target_id = batch["target_id"].to(device, non_blocking=True)
        score = batch["score"].to(device, non_blocking=True)

        if train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(train):
            out = model(image, source_id, target_id)
            for name in ("binary", "sem1", "sem2"):
                if not torch.isfinite(out[name]).all():
                    raise FloatingPointError(
                        f"non-finite {name}: epoch={epoch} step={step}"
                    )

            map_loss, foreground, clean_score = fullmap_balanced_bce(
                out["binary"], score, threshold
            )
            sem_loss = 0.5 * (
                foreground_semantic_ce(
                    out["sem1"], source_id, foreground, class_weight
                )
                + foreground_semantic_ce(
                    out["sem2"], target_id, foreground, class_weight
                )
            )
            dice_loss = soft_dice_loss_from_logits(out["binary"], foreground)
            loss = map_loss + _ASYM_DICE_WEIGHT * dice_loss + args.sem_weight * sem_loss

            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"non-finite loss: epoch={epoch} step={step}"
                )

            if train:
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), args.grad_clip
                )
                if not torch.isfinite(torch.as_tensor(grad_norm)):
                    raise FloatingPointError(
                        f"non-finite gradient: epoch={epoch} step={step}"
                    )
                optimizer.step()

        bs = image.size(0)
        count += bs
        total["loss"] += float(loss.detach()) * bs
        total["map"] += float(map_loss.detach()) * bs
        total["sem"] += float(sem_loss.detach()) * bs
        total["fg_ratio"] += float(foreground.mean()) * bs
        total["score_mean"] += float(clean_score.mean()) * bs

        if train and step % args.log_interval == 0:
            print(
                f"epoch {epoch:03d} step {step:05d}/{len(loader)} "
                f"loss={total['loss']/count:.4f} "
                f"map={total['map']/count:.4f} "
                f"sem={total['sem']/count:.4f} "
                f"fg={total['fg_ratio']/count:.4f}"
            )

    return {k: v / max(count, 1) for k, v in total.items()}
