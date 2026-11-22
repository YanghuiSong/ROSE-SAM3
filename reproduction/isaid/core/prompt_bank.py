import hashlib
import os
import pickle
import re
from contextlib import nullcontext
from difflib import SequenceMatcher

import torch


# Universal remote-sensing synonym dictionary — written ONCE, applies to ALL datasets.
# Unlike per-dataset _exp.txt files, this is a fixed mapping of common terms.
UNIVERSAL_SYNONYMS = {
    "car": ["vehicle", "automobile", "car vehicle"],
    "tree": ["forest", "woodland", "tree canopy"],
    "building": ["house", "structure", "building roof"],
    "road": ["street", "highway", "road surface"],
    "water": ["lake", "river", "sea", "ocean", "water body"],
    "ship": ["boat", "vessel", "ship deck"],
    "plane": ["aircraft", "airplane", "plane wing"],
    "grass": ["lawn", "meadow", "grass field"],
    "vegetation": ["plant", "greenery", "vegetation cover"],
    "vehicle": ["car", "truck", "vehicle roof"],
    "background": ["ground", "terrain"],
    "clutter": ["background clutter", "miscellaneous"],
    "bare": ["barren", "bare ground", "soil"],
    "crop": ["farmland", "agricultural", "crop field"],
    "pavement": ["paved surface", "asphalt", "concrete"],
    "pool": ["swimming pool water", "pool area"],
    "court": ["court surface", "court lines"],
    "field": ["field grass", "field area"],
    "track": ["track lane", "track surface"],
    "diamond": ["diamond shape", "baseball field"],
    "bridge": ["bridge deck", "bridge structure"],
    "helicopter": ["helicopter rotor", "helipad"],
    "roundabout": ["traffic circle", "roundabout center"],
    "harbor": ["port", "dock", "harbor water"],
    "tank": ["storage tank", "oil tank", "tank roof"],
    "roof": ["rooftop", "roof surface", "building top"],
    "facade": ["building facade", "wall surface"],
    "impervious": ["sealed surface", "artificial surface"],
    "surface": ["ground surface", "terrain surface"],
}


class PromptBank:
    """Manages prompt expansion, indexing, and reusable text embeddings."""

    _text_embedding_cache = {}

    def __init__(
        self,
        processor,
        classname_path,
        device,
        expanded_prompt_pool_path=None,
        expanded_prompt_exp_path=None,
        cache_text_embeddings=True,
        enable_expanded_prompt=False,
        inference_dtype="fp32",
        enable_text_embedding_evolution=False,
        text_evolution_num_samples=0,
        text_evolution_noise_std=0.03,
        text_evolution_seed=42,
        text_evolution_include_base=True,
        text_evolution_preserve_norm=True,
        text_evolution_valid_tokens_only=True,
        text_evolution_source="per_prompt",
        text_prototype_aggregation="mean",
        text_prototype_guidance_alpha=0.25,
        auto_expand_templates=False,
        causal_prompts_path=None,
        spurious_prompts_path=None,
    ):
        self.processor = processor
        self.device = device if isinstance(device, torch.device) else torch.device(device)
        self.cache_text_embeddings = cache_text_embeddings
        self.enable_expanded_prompt = enable_expanded_prompt
        self.expanded_prompt_exp_path = expanded_prompt_exp_path
        self.inference_dtype = inference_dtype
        self.enable_text_embedding_evolution = bool(enable_text_embedding_evolution)
        self.text_evolution_num_samples = max(0, int(text_evolution_num_samples))
        self.text_evolution_noise_std = float(text_evolution_noise_std)
        self.text_evolution_seed = int(text_evolution_seed)
        self.text_evolution_include_base = bool(text_evolution_include_base)
        self.text_evolution_preserve_norm = bool(text_evolution_preserve_norm)
        self.text_evolution_valid_tokens_only = bool(text_evolution_valid_tokens_only)
        self.text_evolution_source = str(text_evolution_source).strip().lower()
        self.text_prototype_aggregation = str(text_prototype_aggregation).strip().lower()
        self.text_prototype_guidance_alpha = float(text_prototype_guidance_alpha)
        self.auto_expand_templates = bool(auto_expand_templates)
        self.causal_prompts_path = causal_prompts_path
        self.spurious_prompts_path = spurious_prompts_path
        # Auto-detect dataset name from classname_path: cls_vaihingen.txt → vaihingen
        self.dataset_name = None
        if classname_path:
            import re as _re
            m = _re.search(r'cls[_/]*([a-zA-Z0-9]+)\.txt$', str(classname_path))
            if m:
                self.dataset_name = m.group(1).lower()
        if self.text_evolution_source not in {
            "per_prompt",
            "class_prototype",
            "prototype_guided",
            "prototype_augmented",
            "prototype_distribution",
        }:
            raise ValueError(
                "text_evolution_source must be one of "
                "'per_prompt', 'class_prototype', 'prototype_guided', "
                "'prototype_augmented', or 'prototype_distribution'."
            )
        if self.text_prototype_aggregation != "mean":
            raise ValueError("text_prototype_aggregation currently supports only 'mean'.")
        if self.text_evolution_noise_std <= 0 or self.text_evolution_num_samples <= 0:
            self.enable_text_embedding_evolution = False

        query_words, query_idx = self.get_cls_idx(classname_path)
        print(f"Initial query words from {classname_path}: {len(query_words)}")
        for i, (word, idx) in enumerate(zip(query_words, query_idx[: len(query_words)])):
            print(f"  {i + 1}. {word} (index {idx})")

        self.expanded_prompt_pool = None
        print(f"Looking for expanded prompt pool at: {expanded_prompt_pool_path}")
        if enable_expanded_prompt and expanded_prompt_pool_path and os.path.exists(expanded_prompt_pool_path):
            print(f"Loading expanded prompt pool from {expanded_prompt_pool_path}")
            with open(expanded_prompt_pool_path, "rb") as f:
                self.expanded_prompt_pool = pickle.load(f)

            print(f"Loaded expanded prompt pool with {len(self.expanded_prompt_pool)} classes:")
            for class_name, variants in self.expanded_prompt_pool.items():
                print(f"  {class_name}: {variants}")

            expanded_query_words, expanded_query_idx = self._expand_query_words(
                query_words, query_idx
            )
            if len(expanded_query_words) <= len(query_words):
                fallback_pool = self._load_prompt_pool_from_exp_file(
                    classname_path, query_words, query_idx
                )
                if fallback_pool:
                    fallback_query_words, fallback_query_idx = self._expand_query_words(
                        query_words,
                        query_idx,
                        prompt_pool=fallback_pool,
                    )
                    if len(fallback_query_words) > len(expanded_query_words):
                        print(
                            "Loaded prompt pool did not expand query count; "
                            "falling back to the exp file for prompt expansion."
                        )
                        self.expanded_prompt_pool = fallback_pool
                        expanded_query_words = fallback_query_words
                        expanded_query_idx = fallback_query_idx
            query_words, query_idx = expanded_query_words, expanded_query_idx
            print(f"Using expanded prompt pool with {len(query_words)} query words:")
        else:
            if enable_expanded_prompt:
                fallback_pool = self._load_prompt_pool_from_exp_file(
                    classname_path, query_words, query_idx
                )
                if fallback_pool:
                    self.expanded_prompt_pool = fallback_pool
                    query_words, query_idx = self._expand_query_words(
                        query_words,
                        query_idx,
                        prompt_pool=fallback_pool,
                    )
                    exp_prompt_path = (
                        self.expanded_prompt_exp_path
                        if self.expanded_prompt_exp_path
                        else classname_path.replace(".txt", "_exp.txt")
                    )
                    print(
                        "Expanded prompt pool file unavailable; using prompts parsed "
                        f"from {exp_prompt_path}."
                    )
                    print(f"Using expanded prompt pool with {len(query_words)} query words:")
                elif expanded_prompt_pool_path:
                    print(f"Expanded prompt pool file not found: {expanded_prompt_pool_path}")
                    print(f"Using original {len(query_words)} query words without expansion:")
                else:
                    print("No expanded prompt pool path provided")
                    print(f"Using original {len(query_words)} query words without expansion:")
            elif expanded_prompt_pool_path:
                print(f"Expanded prompt pool file not found: {expanded_prompt_pool_path}")
                print(f"Using original {len(query_words)} query words without expansion:")
            else:
                print("No expanded prompt pool path provided")
                print(f"Using original {len(query_words)} query words without expansion:")

        self.base_query_words = list(query_words)
        self.base_query_idx = list(query_idx)

        # Load cross-domain calibrated causal prompts as AUGMENTATION
        # Supports per-dataset calibration: if dataset_name is set, look for
        # {dataset_name}_causal_prompts.json first, then fall back to causal_prompts.json
        if self.causal_prompts_path:
            prompt_dir = os.path.dirname(self.causal_prompts_path) or "."
            candidate_paths = []
            if self.dataset_name:
                candidate_paths.append(
                    os.path.join(prompt_dir, f"{self.dataset_name}_causal_prompts.json")
                )
            candidate_paths.append(self.causal_prompts_path)
            candidate_paths.append(os.path.join(prompt_dir, "causal_prompts.json"))
            actual_path = next((p for p in candidate_paths if os.path.exists(p)), None)
        else:
            actual_path = None

        if actual_path:
            if actual_path != self.causal_prompts_path:
                print(f"Using calibration prompts: {actual_path}")
            causal = self._load_calibrated_prompts(actual_path)
            added = 0
            for cls_name, prompts in causal.items():
                cid = None
                for w, i in zip(self.base_query_words, self.base_query_idx):
                    if str(w).strip().lower() == str(cls_name).strip().lower():
                        cid = int(i)
                        break
                if cid is not None:
                    for p in prompts[:3]:  # LIMIT: max 3 per class
                        query_words.append(str(p).strip())
                        query_idx.append(cid)
                        added += 1
            if added:
                print(f"Augmented with {added} causal prompts (max 3/class)")

        if self.auto_expand_templates:
            query_words, query_idx = self._auto_expand_query_words(query_words, query_idx)

        self.base_query_words = list(query_words)
        self.base_query_idx = list(query_idx)

        if self.enable_text_embedding_evolution:
            if self.text_evolution_source == "class_prototype":
                query_words, query_idx = self._build_prototype_evolved_query_metadata(
                    self.base_query_words,
                    self.base_query_idx,
                )
            elif self.text_evolution_source in {
                "prototype_augmented",
                "prototype_distribution",
            }:
                query_words, query_idx = self._build_prototype_augmented_query_metadata(
                    self.base_query_words,
                    self.base_query_idx,
                )
            else:
                query_words, query_idx = self._build_evolved_query_metadata(
                    self.base_query_words,
                    self.base_query_idx,
                )
            prototype_sources = {
                "class_prototype",
                "prototype_augmented",
                "prototype_distribution",
            }
            sample_unit = (
                "class" if self.text_evolution_source in prototype_sources else "base"
            )
            print(
                "Enabled Test-Time Text Embedding Evolution: "
                f"source={self.text_evolution_source}, "
                f"base_queries={len(self.base_query_words)}, "
                f"samples_per_{sample_unit}={self.text_evolution_num_samples}, "
                f"include_base={self.text_evolution_include_base}, "
                f"total_queries={len(query_words)}, "
                f"sigma={self.text_evolution_noise_std}, "
                f"seed={self.text_evolution_seed}"
            )

        self.query_words = query_words
        self.query_idx = torch.tensor(query_idx, dtype=torch.int64, device=self.device)
        for i, (word, idx) in enumerate(zip(self.query_words, self.query_idx)):
            print(f"  {i + 1:2d}. {word} (class {int(idx)})")

        self.num_queries = len(self.query_words)
        self.num_cls = int(self.query_idx.max().item()) + 1

        query_words_hash = hashlib.md5("|".join(self.query_words).encode()).hexdigest()
        evolution_cache_suffix = self._text_evolution_cache_suffix()
        self.cache_key = (
            f"{classname_path}_{query_words_hash}_{evolution_cache_suffix}_"
            f"{self.inference_dtype}_{str(device)}"
        )

        if cache_text_embeddings and self.cache_key in PromptBank._text_embedding_cache:
            print(f"Loading cached text embeddings for {self.cache_key}")
            self.text_embeddings = PromptBank._text_embedding_cache[self.cache_key]
        else:
            embedding_source_words = (
                self.base_query_words
                if self.enable_text_embedding_evolution
                else self.query_words
            )
            print(
                "Computing text embeddings for "
                f"{len(embedding_source_words)} query words..."
            )
            self.text_embeddings = self._compute_text_embeddings(embedding_source_words)
            if self.enable_text_embedding_evolution:
                if self.text_evolution_source == "class_prototype":
                    self.text_embeddings = self._build_class_prototype_text_embeddings(
                        self.text_embeddings
                    )
                    self.text_embeddings = self._evolve_text_embeddings(
                        self.text_embeddings
                    )
                elif self.text_evolution_source == "prototype_guided":
                    self.text_embeddings = (
                        self._evolve_text_embeddings_with_prototype_guidance(
                            self.text_embeddings
                        )
                    )
                elif self.text_evolution_source == "prototype_augmented":
                    self.text_embeddings = (
                        self._augment_text_embeddings_with_prototype_variants(
                            self.text_embeddings
                        )
                    )
                elif self.text_evolution_source == "prototype_distribution":
                    self.text_embeddings = (
                        self._augment_text_embeddings_with_prototype_distribution_variants(
                            self.text_embeddings
                        )
                    )
                else:
                    self.text_embeddings = self._evolve_text_embeddings(
                        self.text_embeddings
                    )
            if cache_text_embeddings:
                PromptBank._text_embedding_cache[self.cache_key] = {
                    key: value.detach() if isinstance(value, torch.Tensor) else value
                    for key, value in self.text_embeddings.items()
                }
                print(f"Cached text embeddings for {self.cache_key}")

    def _text_evolution_cache_suffix(self):
        if not self.enable_text_embedding_evolution:
            return "tte_off"
        return (
            "tte_on"
            f"_{self.text_evolution_source}"
            f"_{self.text_prototype_aggregation}"
            f"_alpha{self.text_prototype_guidance_alpha:g}"
            f"_k{self.text_evolution_num_samples}"
            f"_std{self.text_evolution_noise_std:g}"
            f"_seed{self.text_evolution_seed}"
            f"_base{int(self.text_evolution_include_base)}"
            f"_pn{int(self.text_evolution_preserve_norm)}"
            f"_valid{int(self.text_evolution_valid_tokens_only)}"
        )

    def _auto_expand_query_words(self, query_words, query_idx):
        """Safe tokenization variants — same concept, different BPE tokens.

        "impervious_surface" and "impervious surface" encode to DIFFERENT
        BPE token sequences → different embeddings from SAM3's text encoder
        → genuine diversity WITHOUT changing semantics.
        """
        expanded_words = []
        expanded_idx = []
        seen = set()
        for word, class_idx in zip(query_words, query_idx):
            cidx = int(class_idx)
            # 1. Original
            key = (str(word).strip(), cidx)
            if key not in seen:
                seen.add(key)
                expanded_words.append(word)
                expanded_idx.append(class_idx)
            # 2. Space-normalized (alters BPE tokenization)
            space_word = str(word).strip().replace("_", " ")
            if space_word != str(word).strip():
                skey = (space_word, cidx)
                if skey not in seen:
                    seen.add(skey)
                    expanded_words.append(space_word)
                    expanded_idx.append(class_idx)
            # 3. Individual tokens from compound names
            tokens = space_word.split()
            if len(tokens) > 1:
                for token in tokens:
                    tkey = (token, cidx)
                    if tkey not in seen:
                        seen.add(tkey)
                        expanded_words.append(token)
                        expanded_idx.append(class_idx)
        print(
            "Auto BPE expansion: "
            f"{len(query_words)} base → {len(expanded_words)} queries"
        )
        return expanded_words, expanded_idx

    def _build_evolved_query_metadata(self, query_words, query_idx):
        evolved_query_words = []
        evolved_query_idx = []
        # Auto-compound-split: "storage tank" → also add "storage", "tank"
        # This provides GENUINE semantic diversity (different BPE tokens)
        # without manual per-dataset expanded prompt engineering.
        seen_compounds = set()
        for word, class_idx in zip(query_words, query_idx):
            if self.text_evolution_include_base:
                evolved_query_words.append(word)
                evolved_query_idx.append(class_idx)
            # Split compound names on spaces and underscores
            raw = str(word).strip().replace("_", " ")
            tokens = raw.split()
            if len(tokens) > 1:
                for token in tokens:
                    ckey = (token, class_idx)
                    if ckey not in seen_compounds:
                        seen_compounds.add(ckey)
                        evolved_query_words.append(token)
                        evolved_query_idx.append(class_idx)
            for sample_idx in range(self.text_evolution_num_samples):
                evolved_query_words.append(
                    f"{word} [ttee-{sample_idx + 1:03d}]"
                )
                evolved_query_idx.append(class_idx)
        if seen_compounds:
            print(
                f"Auto compound-split: added {len(seen_compounds)} tokens "
                f"from compound class names"
            )
        return evolved_query_words, evolved_query_idx

    def _build_prototype_evolved_query_metadata(self, query_words, query_idx):
        class_to_name = {}
        class_order = []
        for word, class_idx in zip(query_words, query_idx):
            class_idx = int(class_idx)
            if class_idx not in class_to_name:
                class_to_name[class_idx] = word
                class_order.append(class_idx)

        evolved_query_words = []
        evolved_query_idx = []
        for class_idx in class_order:
            prototype_name = f"{class_to_name[class_idx]} [class-prototype]"
            if self.text_evolution_include_base:
                evolved_query_words.append(prototype_name)
                evolved_query_idx.append(class_idx)
            for sample_idx in range(self.text_evolution_num_samples):
                evolved_query_words.append(
                    f"{prototype_name} [ttee-{sample_idx + 1:03d}]"
                )
                evolved_query_idx.append(class_idx)
        return evolved_query_words, evolved_query_idx

    def _build_prototype_augmented_query_metadata(self, query_words, query_idx):
        evolved_query_words = []
        evolved_query_idx = []
        if self.text_evolution_include_base:
            evolved_query_words.extend(query_words)
            evolved_query_idx.extend(query_idx)

        class_to_name = {}
        class_order = []
        for word, class_idx in zip(query_words, query_idx):
            class_idx = int(class_idx)
            if class_idx not in class_to_name:
                class_to_name[class_idx] = word
                class_order.append(class_idx)

        for class_idx in class_order:
            prototype_name = f"{class_to_name[class_idx]} [class-prototype]"
            for sample_idx in range(self.text_evolution_num_samples):
                evolved_query_words.append(
                    f"{prototype_name} [ttee-{sample_idx + 1:03d}]"
                )
                evolved_query_idx.append(class_idx)
        return evolved_query_words, evolved_query_idx

    def _normalize_prompt_token(self, token):
        token = str(token).strip()
        token = token.replace("锛?, ", "").replace("_", " ").replace("-", " ")
        token = re.sub(r"\s+", " ", token)
        return token.lower().strip(" ,")

    def _split_prompt_tokens(self, prompt_text):
        prompt_text = str(prompt_text).strip()
        if not prompt_text:
            return []
        prompt_text = prompt_text.replace("锛?, ", "")
        tokens = [token.strip() for token in prompt_text.split(",") if token.strip()]
        return tokens if tokens else [prompt_text]

    def _match_class_index(self, candidate, class_to_aliases):
        normalized_candidate = self._normalize_prompt_token(candidate)
        if not normalized_candidate:
            return None

        for class_idx, aliases in class_to_aliases.items():
            normalized_aliases = {
                self._normalize_prompt_token(alias) for alias in aliases if alias
            }
            if normalized_candidate in normalized_aliases:
                return class_idx

        candidate_tokens = set(normalized_candidate.split())
        best_class_idx = None
        best_score = 0.0
        best_overlap = 0.0
        best_seq_ratio = 0.0
        for class_idx, aliases in class_to_aliases.items():
            for alias in aliases:
                normalized_alias = self._normalize_prompt_token(alias)
                alias_tokens = set(normalized_alias.split())
                token_overlap = len(candidate_tokens & alias_tokens) / max(
                    len(candidate_tokens | alias_tokens), 1
                )
                seq_ratio = SequenceMatcher(
                    None, normalized_candidate, normalized_alias
                ).ratio()
                score = 0.65 * seq_ratio + 0.35 * token_overlap
                if score > best_score:
                    best_class_idx = class_idx
                    best_score = score
                    best_overlap = token_overlap
                    best_seq_ratio = seq_ratio

        if best_score >= 0.55:
            return best_class_idx
        if best_overlap > 0.0 and best_seq_ratio >= 0.3:
            return best_class_idx
        return None

    def _load_prompt_pool_from_exp_file(self, classname_path, query_words, query_idx):
        exp_classname_path = (
            self.expanded_prompt_exp_path
            if self.expanded_prompt_exp_path
            else classname_path.replace(".txt", "_exp.txt")
        )
        if not os.path.exists(exp_classname_path):
            return None

        class_to_aliases = {}
        class_order = []
        for word, idx in zip(query_words, query_idx):
            class_idx = int(idx)
            if class_idx not in class_to_aliases:
                class_to_aliases[class_idx] = []
                class_order.append(class_idx)
            if word not in class_to_aliases[class_idx]:
                class_to_aliases[class_idx].append(word)

        prompt_pool = {}
        with open(exp_classname_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = self._split_prompt_tokens(line)
                if not parts:
                    continue

                class_idx = self._match_class_index(parts[0], class_to_aliases)
                if class_idx is None:
                    continue

                canonical_alias = class_to_aliases[class_idx][0]
                prompt_variants = prompt_pool.setdefault(
                    canonical_alias, [canonical_alias]
                )
                for part in parts[1:]:
                    cleaned_part = part.strip()
                    if (
                        cleaned_part
                        and cleaned_part not in prompt_variants
                        and cleaned_part not in class_to_aliases[class_idx]
                    ):
                        prompt_variants.append(cleaned_part)

        for class_idx in class_order:
            canonical_alias = class_to_aliases[class_idx][0]
            prompt_pool.setdefault(canonical_alias, [canonical_alias])

        return prompt_pool

    def _expand_query_words(self, query_words, query_idx, prompt_pool=None):
        expanded_query_words = []
        expanded_query_idx = []
        global_seen = set()
        prompt_pool = prompt_pool if prompt_pool is not None else self.expanded_prompt_pool

        class_to_aliases = {}
        class_order = []
        for word, idx in zip(query_words, query_idx):
            class_idx = int(idx)
            if class_idx not in class_to_aliases:
                class_to_aliases[class_idx] = []
                class_order.append(class_idx)
            if word not in class_to_aliases[class_idx]:
                class_to_aliases[class_idx].append(word)

        for class_idx in class_order:
            aliases = class_to_aliases[class_idx]
            local_candidates = []
            local_seen = set()

            def add_local(candidate):
                candidate = candidate.strip()
                if not candidate or candidate in local_seen or candidate in global_seen:
                    return
                local_candidates.append(candidate)
                local_seen.add(candidate)

            matched = False
            normalized_aliases = {
                self._normalize_prompt_token(alias) for alias in aliases if alias
            }
            for pool_key, prompt_variants in prompt_pool.items():
                pool_key_parts = self._split_prompt_tokens(pool_key)
                normalized_pool_key_parts = {
                    self._normalize_prompt_token(part)
                    for part in pool_key_parts
                    if part
                }
                matched_via_alias = any(
                    alias in normalized_pool_key_parts for alias in normalized_aliases
                )
                if not matched_via_alias:
                    matched_class_idx = self._match_class_index(
                        pool_key, class_to_aliases
                    )
                    if matched_class_idx != class_idx:
                        continue
                if matched_via_alias:
                    for alias in aliases:
                        add_local(alias)
                for prompt_variant in prompt_variants:
                    candidates = self._split_prompt_tokens(prompt_variant)
                    for candidate in candidates:
                        add_local(candidate)
                matched = True
                break

            if not matched:
                for alias in aliases:
                    add_local(alias)

            for candidate in local_candidates:
                expanded_query_words.append(candidate)
                expanded_query_idx.append(class_idx)
                global_seen.add(candidate)

        return expanded_query_words, expanded_query_idx

    def _compute_text_embeddings(self, query_words=None):
        query_words = self.query_words if query_words is None else query_words
        with torch.no_grad():
            with self._autocast_context():
                text_outputs = self.processor.model.backbone.forward_text(
                    query_words,
                    device=self.device,
                )

        language_features = text_outputs.get("language_features")
        language_mask = text_outputs.get("language_mask")
        language_embeds = text_outputs.get("language_embeds")

        if language_features is None or language_mask is None:
            raise RuntimeError(
                "SAM3 forward_text did not return required language_features/language_mask"
            )

        print(
            "Computed text embeddings: "
            f"language_features {language_features.shape}, "
            f"language_mask {language_mask.shape}"
        )

        return {
            "language_features": language_features,
            "language_mask": language_mask,
            "language_embeds": language_embeds,
        }

    def _evolve_text_embeddings(self, base_text_embeddings):
        base_features = base_text_embeddings["language_features"]
        base_mask = base_text_embeddings["language_mask"]
        base_embeds = base_text_embeddings.get("language_embeds")
        base_query_count = base_features.shape[1]

        source_indices = []
        variant_mask = []
        for base_idx in range(base_query_count):
            if self.text_evolution_include_base:
                source_indices.append(base_idx)
                variant_mask.append(False)
            for _ in range(self.text_evolution_num_samples):
                source_indices.append(base_idx)
                variant_mask.append(True)

        source_indices = torch.tensor(
            source_indices, device=self.device, dtype=torch.long
        )
        variant_mask = torch.tensor(
            variant_mask, device=self.device, dtype=torch.bool
        )

        evolved_features = self._evolve_sequence_tensor(
            base_features,
            source_indices=source_indices,
            variant_mask=variant_mask,
            language_mask=base_mask.index_select(0, source_indices),
            seed_offset=0,
        )
        evolved_mask = base_mask.index_select(0, source_indices)
        evolved_embeds = None
        if base_embeds is not None:
            evolved_embeds = self._evolve_sequence_tensor(
                base_embeds,
                source_indices=source_indices,
                variant_mask=variant_mask,
                language_mask=evolved_mask,
                seed_offset=1,
            )

        print(
            "Evolved text embeddings with Gaussian noise: "
            f"language_features {base_features.shape} -> {evolved_features.shape}"
        )
        return {
            "language_features": evolved_features,
            "language_mask": evolved_mask,
            "language_embeds": evolved_embeds,
        }

    def _build_class_prototype_text_embeddings(self, text_embeddings):
        (
            prototype_features,
            prototype_masks,
            prototype_embeds,
            _,
        ) = self._compute_class_prototype_tensors(text_embeddings)
        base_features = text_embeddings["language_features"]

        print(
            "Built class prototype text embeddings: "
            f"language_features {base_features.shape} -> {prototype_features.shape}"
        )
        return {
            "language_features": prototype_features,
            "language_mask": prototype_masks,
            "language_embeds": prototype_embeds,
        }

    def _compute_class_prototype_tensors(self, text_embeddings):
        base_features = text_embeddings["language_features"]
        base_mask = text_embeddings["language_mask"]
        base_embeds = text_embeddings.get("language_embeds")
        base_query_idx = torch.tensor(
            self.base_query_idx, device=self.device, dtype=torch.long
        )
        class_indices = torch.unique(base_query_idx, sorted=True)

        prototype_features = []
        prototype_masks = []
        prototype_embeds = [] if base_embeds is not None else None
        for class_idx in class_indices.tolist():
            prompt_indices = torch.nonzero(
                base_query_idx == int(class_idx), as_tuple=False
            ).flatten()
            class_mask = base_mask.index_select(0, prompt_indices)
            prototype_masks.append(class_mask.all(dim=0))
            prototype_features.append(
                self._mask_aware_sequence_mean(
                    base_features.index_select(1, prompt_indices),
                    class_mask,
                )
            )
            if base_embeds is not None:
                prototype_embeds.append(
                    self._mask_aware_sequence_mean(
                        base_embeds.index_select(1, prompt_indices),
                        class_mask,
                    )
                )

        prototype_features = torch.stack(prototype_features, dim=1)
        prototype_masks = torch.stack(prototype_masks, dim=0)
        if prototype_embeds is not None:
            prototype_embeds = torch.stack(prototype_embeds, dim=1)

        return prototype_features, prototype_masks, prototype_embeds, class_indices

    def _evolve_text_embeddings_with_prototype_guidance(self, text_embeddings):
        (
            prototype_features,
            prototype_masks,
            prototype_embeds,
            class_indices,
        ) = self._compute_class_prototype_tensors(text_embeddings)
        base_features = text_embeddings["language_features"]
        base_mask = text_embeddings["language_mask"]
        base_embeds = text_embeddings.get("language_embeds")
        base_query_idx = torch.tensor(
            self.base_query_idx, device=self.device, dtype=torch.long
        )

        class_to_proto_pos = {
            int(class_idx): proto_pos
            for proto_pos, class_idx in enumerate(class_indices.tolist())
        }
        source_indices, variant_mask = self._build_evolution_source_indices(
            base_features.shape[1]
        )
        proto_positions = torch.tensor(
            [
                class_to_proto_pos[int(base_query_idx[int(source_idx)].item())]
                for source_idx in source_indices.tolist()
            ],
            device=self.device,
            dtype=torch.long,
        )

        evolved_features = self._evolve_sequence_tensor(
            base_features,
            source_indices=source_indices,
            variant_mask=variant_mask,
            language_mask=base_mask.index_select(0, source_indices),
            seed_offset=0,
            guidance_tensor=prototype_features.index_select(1, proto_positions),
            guidance_alpha=self.text_prototype_guidance_alpha,
        )
        evolved_mask = base_mask.index_select(0, source_indices)

        evolved_embeds = None
        if base_embeds is not None and prototype_embeds is not None:
            evolved_embeds = self._evolve_sequence_tensor(
                base_embeds,
                source_indices=source_indices,
                variant_mask=variant_mask,
                language_mask=evolved_mask,
                seed_offset=1,
                guidance_tensor=prototype_embeds.index_select(1, proto_positions),
                guidance_alpha=self.text_prototype_guidance_alpha,
            )

        print(
            "Evolved text embeddings with prototype-guided Gaussian noise: "
            f"language_features {base_features.shape} -> {evolved_features.shape}, "
            f"prototype_features {prototype_features.shape}, "
            f"alpha={self.text_prototype_guidance_alpha}"
        )
        return {
            "language_features": evolved_features,
            "language_mask": evolved_mask,
            "language_embeds": evolved_embeds,
        }

    def _augment_text_embeddings_with_prototype_variants(self, text_embeddings):
        (
            prototype_features,
            prototype_masks,
            prototype_embeds,
            _,
        ) = self._compute_class_prototype_tensors(text_embeddings)
        base_features = text_embeddings["language_features"]
        base_mask = text_embeddings["language_mask"]
        base_embeds = text_embeddings.get("language_embeds")
        num_classes = prototype_features.shape[1]

        proto_source_indices = torch.arange(
            num_classes, device=self.device, dtype=torch.long
        ).repeat_interleave(self.text_evolution_num_samples)
        variant_mask = torch.ones(
            proto_source_indices.numel(), device=self.device, dtype=torch.bool
        )

        prototype_variant_features = self._evolve_sequence_tensor(
            prototype_features,
            source_indices=proto_source_indices,
            variant_mask=variant_mask,
            language_mask=prototype_masks.index_select(0, proto_source_indices),
            seed_offset=0,
        )
        prototype_variant_masks = prototype_masks.index_select(0, proto_source_indices)

        feature_parts = []
        mask_parts = []
        embed_parts = [] if base_embeds is not None else None
        if self.text_evolution_include_base:
            feature_parts.append(base_features)
            mask_parts.append(base_mask)
            if embed_parts is not None:
                embed_parts.append(base_embeds)
        feature_parts.append(prototype_variant_features)
        mask_parts.append(prototype_variant_masks)

        if embed_parts is not None and prototype_embeds is not None:
            prototype_variant_embeds = self._evolve_sequence_tensor(
                prototype_embeds,
                source_indices=proto_source_indices,
                variant_mask=variant_mask,
                language_mask=prototype_variant_masks,
                seed_offset=1,
            )
            embed_parts.append(prototype_variant_embeds)

        augmented_features = torch.cat(feature_parts, dim=1)
        augmented_mask = torch.cat(mask_parts, dim=0)
        augmented_embeds = torch.cat(embed_parts, dim=1) if embed_parts else None

        print(
            "Augmented text embeddings with prototype Gaussian variants: "
            f"language_features {base_features.shape} -> {augmented_features.shape}, "
            f"prototype_features {prototype_features.shape}, "
            f"samples_per_class={self.text_evolution_num_samples}"
        )
        return {
            "language_features": augmented_features,
            "language_mask": augmented_mask,
            "language_embeds": augmented_embeds,
        }

    def _augment_text_embeddings_with_prototype_distribution_variants(
        self,
        text_embeddings,
    ):
        (
            prototype_features,
            prototype_masks,
            prototype_embeds,
            prototype_feature_stds,
            prototype_embed_stds,
            _,
        ) = self._compute_class_prototype_distribution_tensors(text_embeddings)
        base_features = text_embeddings["language_features"]
        base_mask = text_embeddings["language_mask"]
        base_embeds = text_embeddings.get("language_embeds")
        num_classes = prototype_features.shape[1]

        proto_source_indices = torch.arange(
            num_classes, device=self.device, dtype=torch.long
        ).repeat_interleave(self.text_evolution_num_samples)
        prototype_variant_masks = prototype_masks.index_select(0, proto_source_indices)
        prototype_variant_features = self._sample_distribution_sequence_tensor(
            center_tensor=prototype_features,
            scale_tensor=prototype_feature_stds,
            source_indices=proto_source_indices,
            language_mask=prototype_variant_masks,
            seed_offset=0,
        )

        feature_parts = []
        mask_parts = []
        embed_parts = [] if base_embeds is not None else None
        if self.text_evolution_include_base:
            feature_parts.append(base_features)
            mask_parts.append(base_mask)
            if embed_parts is not None:
                embed_parts.append(base_embeds)
        feature_parts.append(prototype_variant_features)
        mask_parts.append(prototype_variant_masks)

        if (
            embed_parts is not None
            and prototype_embeds is not None
            and prototype_embed_stds is not None
        ):
            prototype_variant_embeds = self._sample_distribution_sequence_tensor(
                center_tensor=prototype_embeds,
                scale_tensor=prototype_embed_stds,
                source_indices=proto_source_indices,
                language_mask=prototype_variant_masks,
                seed_offset=1,
            )
            embed_parts.append(prototype_variant_embeds)

        augmented_features = torch.cat(feature_parts, dim=1)
        augmented_mask = torch.cat(mask_parts, dim=0)
        augmented_embeds = torch.cat(embed_parts, dim=1) if embed_parts else None

        print(
            "Augmented text embeddings with prototype distribution variants: "
            f"language_features {base_features.shape} -> {augmented_features.shape}, "
            f"prototype_features {prototype_features.shape}, "
            f"samples_per_class={self.text_evolution_num_samples}, "
            f"sigma={self.text_evolution_noise_std}"
        )
        return {
            "language_features": augmented_features,
            "language_mask": augmented_mask,
            "language_embeds": augmented_embeds,
        }

    def _compute_class_prototype_distribution_tensors(self, text_embeddings):
        base_features = text_embeddings["language_features"]
        base_mask = text_embeddings["language_mask"]
        base_embeds = text_embeddings.get("language_embeds")
        base_query_idx = torch.tensor(
            self.base_query_idx, device=self.device, dtype=torch.long
        )
        class_indices = torch.unique(base_query_idx, sorted=True)

        global_feature_mean = self._mask_aware_sequence_mean(base_features, base_mask)
        global_feature_var = self._mask_aware_sequence_var(
            base_features,
            base_mask,
            global_feature_mean,
        )
        global_embed_var = None
        if base_embeds is not None:
            global_embed_mean = self._mask_aware_sequence_mean(base_embeds, base_mask)
            global_embed_var = self._mask_aware_sequence_var(
                base_embeds,
                base_mask,
                global_embed_mean,
            )

        prototype_features = []
        prototype_masks = []
        prototype_embeds = [] if base_embeds is not None else None
        prototype_feature_stds = []
        prototype_embed_stds = [] if base_embeds is not None else None
        for class_idx in class_indices.tolist():
            prompt_indices = torch.nonzero(
                base_query_idx == int(class_idx), as_tuple=False
            ).flatten()
            class_mask = base_mask.index_select(0, prompt_indices)
            class_feature_tensor = base_features.index_select(1, prompt_indices)
            class_feature_mean = self._mask_aware_sequence_mean(
                class_feature_tensor,
                class_mask,
            )
            class_feature_var = self._mask_aware_sequence_var(
                class_feature_tensor,
                class_mask,
                class_feature_mean,
            )
            shrinkage = min(0.5, 1.0 / (float(prompt_indices.numel()) + 1.0))
            class_feature_var = (
                (1.0 - shrinkage) * class_feature_var
                + shrinkage * global_feature_var
            )

            prototype_masks.append(class_mask.all(dim=0))
            prototype_features.append(class_feature_mean)
            prototype_feature_stds.append(class_feature_var.clamp_min(1e-8).sqrt())

            if base_embeds is not None:
                class_embed_tensor = base_embeds.index_select(1, prompt_indices)
                class_embed_mean = self._mask_aware_sequence_mean(
                    class_embed_tensor,
                    class_mask,
                )
                class_embed_var = self._mask_aware_sequence_var(
                    class_embed_tensor,
                    class_mask,
                    class_embed_mean,
                )
                class_embed_var = (
                    (1.0 - shrinkage) * class_embed_var
                    + shrinkage * global_embed_var
                )
                prototype_embeds.append(class_embed_mean)
                prototype_embed_stds.append(class_embed_var.clamp_min(1e-8).sqrt())

        prototype_features = torch.stack(prototype_features, dim=1)
        prototype_masks = torch.stack(prototype_masks, dim=0)
        prototype_feature_stds = torch.stack(prototype_feature_stds, dim=1)
        if prototype_embeds is not None:
            prototype_embeds = torch.stack(prototype_embeds, dim=1)
            prototype_embed_stds = torch.stack(prototype_embed_stds, dim=1)

        return (
            prototype_features,
            prototype_masks,
            prototype_embeds,
            prototype_feature_stds,
            prototype_embed_stds,
            class_indices,
        )

    def _mask_aware_sequence_mean(self, sequence_tensor, language_mask):
        valid_weights = (~language_mask.bool()).transpose(0, 1).unsqueeze(-1)
        valid_weights = valid_weights.to(dtype=sequence_tensor.dtype)
        weighted_sum = (sequence_tensor * valid_weights).sum(dim=1)
        denom = valid_weights.sum(dim=1).clamp_min(1.0)
        return weighted_sum / denom

    def _mask_aware_sequence_var(self, sequence_tensor, language_mask, mean_tensor):
        valid_weights = (~language_mask.bool()).transpose(0, 1).unsqueeze(-1)
        valid_weights = valid_weights.to(dtype=sequence_tensor.dtype)
        centered = sequence_tensor - mean_tensor.unsqueeze(1)
        weighted_sq = centered.square() * valid_weights
        denom = valid_weights.sum(dim=1).clamp_min(1.0)
        return weighted_sq.sum(dim=1) / denom

    def _build_evolution_source_indices(self, base_query_count):
        source_indices = []
        variant_mask = []
        for base_idx in range(base_query_count):
            if self.text_evolution_include_base:
                source_indices.append(base_idx)
                variant_mask.append(False)
            for _ in range(self.text_evolution_num_samples):
                source_indices.append(base_idx)
                variant_mask.append(True)

        return (
            torch.tensor(source_indices, device=self.device, dtype=torch.long),
            torch.tensor(variant_mask, device=self.device, dtype=torch.bool),
        )

    def _evolve_sequence_tensor(
        self,
        base_tensor,
        source_indices,
        variant_mask,
        language_mask=None,
        seed_offset=0,
        guidance_tensor=None,
        guidance_alpha=0.0,
    ):
        evolved_tensor = base_tensor.index_select(1, source_indices).clone()
        if not variant_mask.any():
            return evolved_tensor

        generator_device = evolved_tensor.device
        generator = torch.Generator(device=generator_device)
        generator.manual_seed(self.text_evolution_seed + seed_offset)
        noise = torch.randn(
            evolved_tensor.shape,
            generator=generator,
            device=evolved_tensor.device,
            dtype=torch.float32,
        ).to(dtype=evolved_tensor.dtype)

        update_mask = variant_mask.view(1, -1, 1)
        if self.text_evolution_valid_tokens_only and language_mask is not None:
            valid_token_mask = (~language_mask.bool()).transpose(0, 1).unsqueeze(-1)
            if valid_token_mask.any():
                update_mask = update_mask & valid_token_mask

        center_tensor = evolved_tensor
        if guidance_tensor is not None and guidance_alpha > 0:
            center_tensor = torch.lerp(
                evolved_tensor,
                guidance_tensor.to(dtype=evolved_tensor.dtype),
                min(max(float(guidance_alpha), 0.0), 1.0),
            )

        perturbed_tensor = center_tensor + self.text_evolution_noise_std * noise
        if self.text_evolution_preserve_norm:
            base_norm = evolved_tensor.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            perturbed_norm = perturbed_tensor.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            perturbed_tensor = perturbed_tensor * (base_norm / perturbed_norm)
        return torch.where(update_mask, perturbed_tensor, evolved_tensor)

    def _sample_distribution_sequence_tensor(
        self,
        center_tensor,
        scale_tensor,
        source_indices,
        language_mask=None,
        seed_offset=0,
    ):
        sampled_tensor = center_tensor.index_select(1, source_indices).clone()
        sampled_scale = scale_tensor.index_select(1, source_indices).to(
            dtype=sampled_tensor.dtype
        )

        generator = torch.Generator(device=sampled_tensor.device)
        generator.manual_seed(self.text_evolution_seed + seed_offset)
        noise = torch.randn(
            sampled_tensor.shape,
            generator=generator,
            device=sampled_tensor.device,
            dtype=torch.float32,
        ).to(dtype=sampled_tensor.dtype)

        update_mask = torch.ones(
            sampled_tensor.shape[:2] + (1,),
            device=sampled_tensor.device,
            dtype=torch.bool,
        )
        if self.text_evolution_valid_tokens_only and language_mask is not None:
            valid_token_mask = (~language_mask.bool()).transpose(0, 1).unsqueeze(-1)
            if valid_token_mask.any():
                update_mask = update_mask & valid_token_mask

        perturbed_tensor = (
            sampled_tensor
            + self.text_evolution_noise_std * sampled_scale * noise
        )
        if self.text_evolution_preserve_norm:
            base_norm = sampled_tensor.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            perturbed_norm = perturbed_tensor.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            perturbed_tensor = perturbed_tensor * (base_norm / perturbed_norm)
        return torch.where(update_mask, perturbed_tensor, sampled_tensor)

    def _autocast_context(self):
        if self.device.type != "cuda":
            return nullcontext()
        if self.inference_dtype == "bf16":
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if self.inference_dtype == "fp16":
            return torch.autocast(device_type="cuda", dtype=torch.float16)
        return nullcontext()

    def build_backbone_out(
        self,
        backbone_out_image_only,
        start_idx,
        end_idx,
        image_repeats=1,
    ):
        query_indices = torch.arange(
            start_idx, end_idx, device=self.device, dtype=torch.long
        )
        return self.build_backbone_out_by_indices(
            backbone_out_image_only=backbone_out_image_only,
            query_indices=query_indices,
            image_repeats=image_repeats,
        )

    def build_backbone_out_by_indices(
        self,
        backbone_out_image_only,
        query_indices,
        image_repeats=1,
    ):
        backbone_out = dict(backbone_out_image_only)
        if not isinstance(query_indices, torch.Tensor):
            query_indices = torch.tensor(
                query_indices, device=self.device, dtype=torch.long
            )
        else:
            query_indices = query_indices.to(device=self.device, dtype=torch.long)

        language_features = self.text_embeddings["language_features"].index_select(
            1, query_indices
        )
        language_mask = self.text_embeddings["language_mask"].index_select(
            0, query_indices
        )
        language_embeds = self.text_embeddings.get("language_embeds")

        if image_repeats > 1:
            language_features = language_features.repeat(1, image_repeats, 1)
            language_mask = language_mask.repeat(image_repeats, 1)
            if language_embeds is not None:
                language_embeds = language_embeds.index_select(1, query_indices).repeat(
                    1, image_repeats, 1
                )
        elif language_embeds is not None:
            language_embeds = language_embeds.index_select(1, query_indices)

        backbone_out["language_features"] = language_features
        backbone_out["language_mask"] = language_mask
        if language_embeds is not None:
            backbone_out["language_embeds"] = language_embeds
        return backbone_out

    @staticmethod
    def _load_calibrated_prompts(path):
        """Load calibrated prompt JSON file."""
        import json
        with open(path, "r") as f:
            return json.load(f)

    @staticmethod
    def get_cls_idx(path):
        with open(path, "r") as f:
            name_sets = f.readlines()

        class_names = []
        class_indices = []
        for idx, name_set in enumerate(name_sets):
            names_i = [item.strip() for item in name_set.split(",")]
            class_names += names_i
            class_indices += [idx for _ in range(len(names_i))]

        class_names = [item.replace("\n", "") for item in class_names]
        return class_names, class_indices
