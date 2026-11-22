import torch
import torch.nn.functional as F

from core.fusion_heads import semantic_instance_cooperative_fusion


class GroundingResultReducer:
    """Fuses raw SAM3 outputs into per-slot segmentation logits."""

    def __init__(
        self,
        device,
        confidence_threshold=0.5,
        use_sem_seg=True,
        use_presence_score=True,
        use_transformer_decoder=True,
        semantic_instance_fusion="max",
        semantic_fusion_alpha=0.7,
        upsnet_conflict_weight=4.0,
        upsnet_confidence_weight=2.0,
        upsnet_unknown_bias=0.0,
        gtfree_decoder_calibration_enabled=False,
        gtfree_decoder_semantic_weight=0.65,
        gtfree_decoder_min_gate=0.35,
        gtfree_decoder_area_sigma=0.85,
        mask_query_chunk_size=32,
        slot_chunk_size=4,
        decoder_topk_masks=0,
    ):
        self.device = device if isinstance(device, torch.device) else torch.device(device)
        self.confidence_threshold = confidence_threshold
        self.use_sem_seg = use_sem_seg
        self.use_presence_score = use_presence_score
        self.use_transformer_decoder = use_transformer_decoder
        self.semantic_instance_fusion = str(semantic_instance_fusion).strip().lower()
        self.semantic_fusion_alpha = float(semantic_fusion_alpha)
        self.upsnet_conflict_weight = float(upsnet_conflict_weight)
        self.upsnet_confidence_weight = float(upsnet_confidence_weight)
        self.upsnet_unknown_bias = float(upsnet_unknown_bias)
        self.gtfree_decoder_calibration_enabled = bool(gtfree_decoder_calibration_enabled)
        self.gtfree_decoder_semantic_weight = float(gtfree_decoder_semantic_weight)
        self.gtfree_decoder_min_gate = float(gtfree_decoder_min_gate)
        self.gtfree_decoder_area_sigma = float(gtfree_decoder_area_sigma)
        self.mask_query_chunk_size = max(1, int(mask_query_chunk_size))
        self.slot_chunk_size = max(1, int(slot_chunk_size))
        self.decoder_topk_masks = int(decoder_topk_masks)

    def _pgrf_fuse(
        self,
        semantic_component,
        instance_component,
        presence_scores,
        max_instance_scores,
    ):
        agreement = 1.0 - (semantic_component - instance_component).abs()
        residual_gate = (
            presence_scores.view(-1, 1, 1)
            * max_instance_scores.view(-1, 1, 1)
            * agreement.clamp(0.0, 1.0)
        ).clamp(0.0, 1.0)
        instance_advantage = (instance_component - semantic_component).clamp(min=0.0)
        return (semantic_component + residual_gate * instance_advantage).clamp(0.0, 1.0)

    def reduce_slot_outputs(self, outputs, slot_count, output_size, return_components=False):
        height, width = output_size
        slot_logits = torch.zeros((slot_count, height, width), device=self.device)
        semantic_component = torch.zeros((slot_count, height, width), device=self.device)
        instance_component = torch.zeros((slot_count, height, width), device=self.device)
        instance_best_component = torch.zeros((slot_count, height, width), device=self.device)
        max_instance_scores = torch.zeros(slot_count, device=self.device)

        presence_logits = outputs.get("presence_logit_dec")
        if presence_logits is None:
            presence_scores = torch.ones(slot_count, device=self.device)
        else:
            presence_scores = presence_logits.sigmoid().reshape(slot_count, -1)[:, 0]

        if self.use_sem_seg and "semantic_seg" in outputs:
            semantic_logits = outputs["semantic_seg"]
            if semantic_logits.ndim == 3:
                semantic_logits = semantic_logits.unsqueeze(1)
            if semantic_logits.shape[-2:] != (height, width):
                semantic_logits = F.interpolate(
                    semantic_logits,
                    size=(height, width),
                    mode="bilinear",
                    align_corners=False,
                )
            semantic_component = semantic_logits[:, 0].sigmoid()

        if (
            self.use_transformer_decoder
            and "pred_masks" in outputs
            and "pred_logits" in outputs
            and outputs["pred_masks"].shape[1] > 0
        ):
            masks = outputs["pred_masks"]
            if masks.ndim == 5 and masks.shape[2] == 1:
                masks = masks.squeeze(2)
            if masks.ndim != 4:
                raise RuntimeError(f"Unexpected pred_masks shape: {tuple(masks.shape)}")

            object_scores = outputs["pred_logits"].sigmoid()
            if object_scores.ndim == 3 and object_scores.shape[-1] == 1:
                object_scores = object_scores.squeeze(-1)
            object_scores = object_scores * presence_scores.view(-1, 1)
            if (
                self.decoder_topk_masks > 0
                and object_scores.shape[1] > self.decoder_topk_masks
            ):
                topk_scores, topk_indices = object_scores.topk(
                    self.decoder_topk_masks, dim=1
                )
                gather_index = topk_indices.view(
                    topk_indices.shape[0],
                    topk_indices.shape[1],
                    1,
                    1,
                ).expand(-1, -1, masks.shape[-2], masks.shape[-1])
                masks = masks.gather(dim=1, index=gather_index)
                object_scores = topk_scores
            valid_scores = object_scores > self.confidence_threshold
            max_instance_scores = object_scores.max(dim=1).values

            num_masks = masks.shape[1]
            for slot_start in range(0, slot_count, self.slot_chunk_size):
                slot_end = min(slot_start + self.slot_chunk_size, slot_count)
                chunk_masks = masks[slot_start:slot_end]
                chunk_scores = object_scores[slot_start:slot_end]
                chunk_valid = valid_scores[slot_start:slot_end]
                chunk_best = torch.zeros(
                    (slot_end - slot_start, height, width), device=self.device
                )
                chunk_noisy_or = torch.zeros(
                    (slot_end - slot_start, height, width), device=self.device
                )

                for query_start in range(0, num_masks, self.mask_query_chunk_size):
                    query_end = min(query_start + self.mask_query_chunk_size, num_masks)
                    valid_chunk = chunk_valid[:, query_start:query_end]
                    if not valid_chunk.any():
                        continue

                    sub_masks = chunk_masks[:, query_start:query_end]
                    if sub_masks.shape[-2:] != (height, width):
                        sub_masks = F.interpolate(
                            sub_masks.reshape(-1, 1, *sub_masks.shape[-2:]),
                            size=(height, width),
                            mode="bilinear",
                            align_corners=False,
                        ).reshape(
                            slot_end - slot_start,
                            query_end - query_start,
                            height,
                            width,
                        )

                    sub_masks = sub_masks.sigmoid()
                    sub_scores = chunk_scores[:, query_start:query_end] * valid_chunk
                    if self.gtfree_decoder_calibration_enabled:
                        sub_scores = self._calibrate_decoder_mask_scores(
                            sub_masks=sub_masks,
                            sub_scores=sub_scores,
                            semantic_component=semantic_component[slot_start:slot_end],
                        )
                    sub_best = (
                        sub_masks * sub_scores.unsqueeze(-1).unsqueeze(-1)
                    ).amax(dim=1)
                    sub_weighted = sub_masks * sub_scores.unsqueeze(-1).unsqueeze(-1)
                    sub_noisy_or = 1.0 - torch.prod(
                        1.0 - sub_weighted.clamp(min=0.0, max=1.0), dim=1
                    )
                    chunk_best = torch.maximum(chunk_best, sub_best)
                    chunk_noisy_or = 1.0 - (
                        (1.0 - chunk_noisy_or) * (1.0 - sub_noisy_or)
                    )

                instance_component[slot_start:slot_end] = chunk_noisy_or
                instance_best_component[slot_start:slot_end] = chunk_best

        if self.use_sem_seg and self.use_transformer_decoder:
            if self.semantic_instance_fusion == "max":
                slot_logits = torch.maximum(
                    semantic_component,
                    instance_best_component,
                )
            elif self.semantic_instance_fusion == "pgrf":
                slot_logits = self._pgrf_fuse(
                    semantic_component,
                    instance_best_component,
                    presence_scores.clamp(0.0, 1.0),
                    max_instance_scores.clamp(0.0, 1.0),
                )
            elif self.semantic_instance_fusion == "sich":
                slot_logits = semantic_instance_cooperative_fusion(
                    semantic_component,
                    instance_best_component,
                    presence_scores.clamp(0.0, 1.0),
                    max_instance_scores.clamp(0.0, 1.0),
                )
            else:
                raise ValueError(
                    f"Unsupported semantic_instance_fusion: {self.semantic_instance_fusion}"
                )
        elif self.use_sem_seg:
            slot_logits = semantic_component
        elif self.use_transformer_decoder:
            slot_logits = instance_best_component

        if self.use_presence_score:
            slot_logits *= presence_scores.view(-1, 1, 1)
            semantic_component *= presence_scores.view(-1, 1, 1)
            instance_component *= presence_scores.view(-1, 1, 1)

        if return_components:
            return {
                "fused_logits": slot_logits,
                "semantic_logits": semantic_component,
                "instance_logits": instance_component,
                "instance_best_logits": instance_best_component,
                "presence_scores": presence_scores,
                "max_instance_scores": max_instance_scores,
            }

        return slot_logits

    def _calibrate_decoder_mask_scores(self, sub_masks, sub_scores, semantic_component):
        """GT-free decoder mask score calibration.

        SAM3 produces semantic logits and multiple transformer-decoder masks for
        the same text slot. A decoder mask is reliable when its spatial support
        agrees with the semantic head for that same prompt. This function
        down-weights masks with poor semantic overlap before best-mask/noisy-or
        reduction, without labels or training.
        """
        eps = 1e-6
        sem = semantic_component.unsqueeze(1).clamp(0.0, 1.0)
        masks = sub_masks.clamp(0.0, 1.0)

        inter = (masks * sem).sum(dim=(-2, -1))
        mask_mass = masks.sum(dim=(-2, -1)).clamp_min(eps)
        sem_mass = sem.sum(dim=(-2, -1)).clamp_min(eps)
        union = (masks + sem - masks * sem).sum(dim=(-2, -1)).clamp_min(eps)
        soft_iou = (inter / union).clamp(0.0, 1.0)
        containment = (inter / mask_mass).clamp(0.0, 1.0)
        semantic_agreement = (
            self.gtfree_decoder_semantic_weight * containment
            + (1.0 - self.gtfree_decoder_semantic_weight) * soft_iou
        ).clamp(0.0, 1.0)

        mask_area = (mask_mass / float(masks.shape[-2] * masks.shape[-1])).clamp_min(eps)
        sem_area = (sem_mass / float(masks.shape[-2] * masks.shape[-1])).clamp_min(eps)
        area_score = torch.exp(
            -(
                (torch.log(mask_area) - torch.log(sem_area))
                / max(self.gtfree_decoder_area_sigma, eps)
            ).pow(2)
        ).clamp(0.0, 1.0)

        gate = (
            self.gtfree_decoder_min_gate
            + (1.0 - self.gtfree_decoder_min_gate)
            * semantic_agreement
            * (0.50 + 0.50 * area_score)
        ).clamp(0.0, 1.0)
        return sub_scores * gate
