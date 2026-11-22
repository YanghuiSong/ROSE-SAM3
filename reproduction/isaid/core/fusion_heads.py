import torch
import torch.nn.functional as F


def semantic_instance_cooperative_fusion(
    semantic_probs,
    instance_probs,
    presence_scores,
    max_instance_scores,
    class_instance_weights=None,
    chunk_size=4,
    eps=1e-4,
):
    """Training-free semantic-instance cooperative head.

    This is the stable SICH variant used for the 65.36 Vaihingen result:
    PGRF is kept as an anchor, while class-aware instance evidence adds a
    conservative positive residual for instance-friendly prompts.
    """
    q = semantic_probs.shape[0]
    chunk_size = max(1, int(chunk_size))
    fused_out = torch.empty_like(semantic_probs)
    weights = None
    if class_instance_weights is not None:
        weights = class_instance_weights.to(
            device=semantic_probs.device,
            dtype=semantic_probs.dtype,
        ).clamp(0.0, 1.0)

    for start in range(0, q, chunk_size):
        end = min(start + chunk_size, q)
        semantic = semantic_probs[start:end].clamp(0.0, 1.0)
        instance = instance_probs[start:end].clamp(0.0, 1.0)
        presence = presence_scores[start:end].view(-1, 1, 1).clamp(0.0, 1.0)
        inst_score = max_instance_scores[start:end].view(-1, 1, 1).clamp(0.0, 1.0)
        if weights is None:
            class_gate = torch.ones_like(presence)
        else:
            class_gate = weights[start:end].view(-1, 1, 1)

        agreement = (1.0 - (semantic - instance).abs()).clamp(0.0, 1.0)
        uncertainty = (1.0 - (semantic - 0.5).abs() * 2.0).clamp(0.0, 1.0)
        residual = (instance - semantic).clamp_min(0.0)

        pgrf_gate = (presence * inst_score * agreement).clamp(0.0, 1.0)
        pgrf_anchor = semantic + pgrf_gate * residual

        instance_gate = presence * inst_score * class_gate
        residual_gate = instance_gate * (0.35 + 0.65 * uncertainty) * (
            0.35 + 0.65 * agreement
        )

        if instance.shape[-1] > 1 and instance.shape[-2] > 1:
            pooled_max = F.max_pool2d(instance.unsqueeze(1), 3, stride=1, padding=1).squeeze(1)
            pooled_min = -F.max_pool2d((-instance).unsqueeze(1), 3, stride=1, padding=1).squeeze(1)
            boundary = (pooled_max - pooled_min).clamp(0.0, 1.0)
            boundary_term = 0.18 * instance_gate * boundary * uncertainty * residual
        else:
            boundary_term = 0.0

        conflict = (1.0 - agreement) * instance_gate * (1.0 - uncertainty)
        suppression = 0.04 * conflict * (semantic - instance).clamp_min(0.0)

        fused = semantic + residual_gate * residual + boundary_term - suppression
        fused = pgrf_anchor + class_gate * (fused - pgrf_anchor)
        fused_out[start:end] = fused.clamp(eps, 1.0 - eps)

    return fused_out
