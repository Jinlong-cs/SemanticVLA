"""Export pi.cpp QwenVLA/SemanticVLA-LIBERO ONNX assets."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from semanticvla.model.framework.base_framework import baseframework
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask
from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb, eager_attention_forward

MODEL_NAME = "qwenvla"
PACKAGE_NAME = "qwenvla_libero"
ONNX_OPSET = 20
LIBERO_SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
PROMPT_CACHE_DIR = "prompt_cache/libero"
PROMPT_DUMMY_IMAGE_SIZE = 224
QWEN_IMAGE_SIZE = 256
QWEN_PIXEL_SHAPE = (512, 1536)
QWEN_IMAGE_GRID_THW = ((1, 16, 16), (1, 16, 16))
BACKBONE_OUTPUT_SCALE = 128.0
QWENVLA_INFERENCE_STEPS = 10
SEMANTIC_GENERATED_LEN = 45
SEMANTIC_FULL_SEQ_LEN = 275
DECODE_MAX_PAST_LEN = SEMANTIC_FULL_SEQ_LEN - 1
EXPORT_DTYPE = torch.float16


def _cache_output_names(prefix: str) -> list[str]:
    names = []
    for layer_idx in range(36):
        names.extend((f"{prefix}_key_{layer_idx}", f"{prefix}_value_{layer_idx}"))
    return names


def _flat_cache(past_key_values: object) -> tuple[torch.Tensor, ...]:
    if hasattr(past_key_values, "to_legacy_cache"):
        past_key_values = past_key_values.to_legacy_cache()
    flat = []
    for key, value in past_key_values:
        flat.extend((key, value))
    return tuple(flat)


class QwenVlaActionStep(torch.nn.Module):
    def __init__(self, action_model: torch.nn.Module) -> None:
        super().__init__()
        self.action_model = action_model

    def forward(
        self,
        last_hidden: torch.Tensor,
        actions: torch.Tensor,
        timestep: torch.Tensor,
    ) -> torch.Tensor:
        action_model = self.action_model
        last_hidden = last_hidden.float() * BACKBONE_OUTPUT_SCALE
        actions = actions.float()
        action_features = action_model.action_encoder(actions, timestep)
        if action_model.config.add_pos_embed:
            pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=actions.device)
            action_features = action_features + action_model.position_embedding(pos_ids).unsqueeze(0)
        future_tokens = action_model.future_tokens.weight.unsqueeze(0).expand(last_hidden.shape[0], -1, -1)
        sa_embs = torch.cat((future_tokens, action_features), dim=1)
        model_output = action_model.model(
            hidden_states=sa_embs,
            encoder_hidden_states=last_hidden,
            timestep=timestep,
        )
        pred = action_model.action_decoder(model_output)
        pred_velocity = pred[:, -action_model.action_horizon :]
        return actions + (1.0 / action_model.num_inference_timesteps) * pred_velocity


class QwenVlaActionLoop(torch.nn.Module):
    def __init__(self, action_model: torch.nn.Module) -> None:
        super().__init__()
        self.step = QwenVlaActionStep(action_model)
        self.steps = int(action_model.num_inference_timesteps)
        timestep_values = torch.arange(self.steps, dtype=torch.long) * int(action_model.num_timestep_buckets)
        timestep_values = torch.div(timestep_values, self.steps, rounding_mode="floor")
        self.register_buffer("timestep_values", timestep_values, persistent=False)

    def forward(
        self,
        last_hidden: torch.Tensor,
        actions: torch.Tensor,
    ) -> torch.Tensor:
        for step in range(self.steps):
            timestep = self.timestep_values[step].reshape(1).to(device=actions.device)
            actions = self.step(last_hidden, actions, timestep)
        return actions


class QwenVlaBackbone(torch.nn.Module):
    def __init__(self, qwen_vl_interface: torch.nn.Module) -> None:
        super().__init__()
        self.qwen_vl_interface = qwen_vl_interface
        self.register_buffer(
            "image_grid_thw",
            torch.tensor(QWEN_IMAGE_GRID_THW, dtype=torch.long),
            persistent=False,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        visual_select: torch.Tensor,
        pixel_values: torch.Tensor,
    ) -> torch.Tensor:
        model = self.qwen_vl_interface.model.model
        inputs_embeds = model.get_input_embeddings()(input_ids)
        image_embeds, deepstack_image_embeds = model.get_image_features(pixel_values, self.image_grid_thw)
        image_embeds = torch.cat(image_embeds, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
        inputs_embeds = inputs_embeds * (1.0 - visual_select.sum(dim=-1, keepdim=True))
        inputs_embeds = inputs_embeds + torch.matmul(visual_select, image_embeds)

        hidden_states = inputs_embeds
        position_embeddings = model.language_model.rotary_emb(hidden_states, position_ids)
        for layer_idx, decoder_layer in enumerate(model.language_model.layers):
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=attention_mask,
                position_embeddings=position_embeddings,
                use_cache=False,
            )
            if layer_idx in range(len(deepstack_image_embeds)):
                visual_delta = torch.matmul(
                    visual_select,
                    deepstack_image_embeds[layer_idx].to(hidden_states.device, hidden_states.dtype),
                )
                hidden_states = hidden_states + visual_delta

        return (hidden_states / BACKBONE_OUTPUT_SCALE).float()


class QwenSemanticPrefill(torch.nn.Module):
    def __init__(self, qwen: torch.nn.Module) -> None:
        super().__init__()
        self.qwen = qwen
        self.register_buffer(
            "image_grid_thw",
            torch.tensor(QWEN_IMAGE_GRID_THW, dtype=torch.long),
            persistent=False,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        visual_select: torch.Tensor,
        pixel_values: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        model = self.qwen.model
        inputs_embeds = model.get_input_embeddings()(input_ids)
        image_embeds, deepstack_image_embeds = model.get_image_features(pixel_values, self.image_grid_thw)
        image_embeds = torch.cat(image_embeds, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
        inputs_embeds = inputs_embeds * (1.0 - visual_select.sum(dim=-1, keepdim=True))
        inputs_embeds = inputs_embeds + torch.matmul(visual_select, image_embeds)

        hidden_states = inputs_embeds
        cache_position = torch.arange(input_ids.shape[1], device=input_ids.device)
        past_key_values = DynamicCache(config=model.language_model.config)
        position_embeddings = model.language_model.rotary_emb(hidden_states, position_ids)
        for layer_idx, decoder_layer in enumerate(model.language_model.layers):
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=attention_mask,
                position_embeddings=position_embeddings,
                past_key_values=past_key_values,
                cache_position=cache_position,
                use_cache=True,
            )
            if layer_idx in range(len(deepstack_image_embeds)):
                visual_delta = torch.matmul(
                    visual_select,
                    deepstack_image_embeds[layer_idx].to(hidden_states.device, hidden_states.dtype),
                )
                hidden_states = hidden_states + visual_delta

        hidden_states = model.language_model.norm(hidden_states)
        logits = self.qwen.lm_head(hidden_states[:, -1:, :])[:, -1, :].float()
        return (logits, *_flat_cache(past_key_values))


class QwenSemanticDecodeDelta(torch.nn.Module):
    def __init__(self, qwen: torch.nn.Module) -> None:
        super().__init__()
        self.qwen = qwen

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        cache_position: torch.Tensor,
        position_ids: torch.Tensor,
        *past_flat: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        model = self.qwen.model
        hidden_states = model.get_input_embeddings()(input_ids)
        hidden_states = hidden_states + cache_position.to(dtype=hidden_states.dtype).reshape(1, 1, 1) * 0.0
        position_embeddings = model.language_model.rotary_emb(hidden_states, position_ids)
        new_flat = []
        for layer_idx, decoder_layer in enumerate(model.language_model.layers):
            residual = hidden_states
            normed = decoder_layer.input_layernorm(hidden_states)
            attn = decoder_layer.self_attn
            input_shape = normed.shape[:-1]
            hidden_shape = (*input_shape, -1, attn.head_dim)

            query_states = attn.q_norm(attn.q_proj(normed).view(hidden_shape)).transpose(1, 2)
            key_states = attn.k_norm(attn.k_proj(normed).view(hidden_shape)).transpose(1, 2)
            value_states = attn.v_proj(normed).view(hidden_shape).transpose(1, 2)
            cos, sin = position_embeddings
            query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

            past_key = past_flat[2 * layer_idx]
            past_value = past_flat[2 * layer_idx + 1]
            key_all = torch.cat((past_key, key_states), dim=2)
            value_all = torch.cat((past_value, value_states), dim=2)
            attn_output, _ = eager_attention_forward(
                attn,
                query_states,
                key_all,
                value_all,
                attention_mask,
                dropout=0.0,
                scaling=attn.scaling,
            )
            attn_output = attn_output.reshape(*input_shape, -1).contiguous()
            hidden_states = residual + attn.o_proj(attn_output)

            residual = hidden_states
            hidden_states = decoder_layer.post_attention_layernorm(hidden_states)
            hidden_states = decoder_layer.mlp(hidden_states)
            hidden_states = residual + hidden_states
            new_flat.extend((key_states, value_states))

        hidden_states = model.language_model.norm(hidden_states)
        logits = self.qwen.lm_head(hidden_states[:, -1:, :])[:, -1, :].float()
        return (logits, *new_flat)


def _copy_qwen_assets(base_vlm: Path, output_dir: Path) -> None:
    qwen_dir = output_dir / "qwen"
    qwen_dir.mkdir(parents=True, exist_ok=True)
    for path in base_vlm.iterdir():
        if path.is_file() and path.suffix in {".json", ".txt"}:
            shutil.copy2(path, qwen_dir / path.name)


def _task_language(path: Path) -> str:
    name = path.name
    if name[0].isupper():
        offset = 8 if "SCENE10" in name else 7
        name = name[name.find("SCENE") + offset :]
    return name.removesuffix(".bddl").replace("_", " ")


def _libero_tasks(bddl_root: Path) -> list[tuple[str, int, str]]:
    tasks = []
    for suite in LIBERO_SUITES:
        for task_id, path in enumerate(sorted((bddl_root / suite).glob("*.bddl"))):
            tasks.append((suite, task_id, _task_language(path)))
    return tasks


def _build_prompt_input(model: torch.nn.Module, task: str) -> tuple[np.ndarray, np.ndarray]:
    image = Image.fromarray(
        np.full((PROMPT_DUMMY_IMAGE_SIZE, PROMPT_DUMMY_IMAGE_SIZE, 3), 127, dtype=np.uint8),
        mode="RGB",
    )
    inputs = model.qwen_vl_interface.build_qwenvl_inputs(
        images=[[image, image]],
        instructions=[task],
        prompt_suffix=model._semantic_prompt_suffix(),
    )
    return (
        inputs["input_ids"][0].detach().cpu().numpy().astype(np.int64),
        inputs["attention_mask"][0].detach().cpu().numpy().astype(np.int64),
    )


def _prompt_position_and_mask(
    model: torch.nn.Module,
    input_ids: np.ndarray,
    attention_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    input_ids_t = torch.from_numpy(input_ids[None]).to(device="cuda", dtype=torch.long)
    attention_mask_t = torch.from_numpy(attention_mask[None]).to(device="cuda", dtype=torch.long)
    image_grid_thw = torch.tensor(QWEN_IMAGE_GRID_THW, dtype=torch.long, device="cuda")
    qwen_model = model.qwen_vl_interface.model.model

    position_ids, _ = qwen_model.get_rope_index(
        input_ids_t,
        image_grid_thw=image_grid_thw,
        attention_mask=attention_mask_t,
    )
    inputs_embeds = qwen_model.get_input_embeddings()(input_ids_t)
    cache_position = torch.arange(input_ids_t.shape[1], device=input_ids_t.device)
    mask = create_causal_mask(
        config=qwen_model.language_model.config,
        input_embeds=inputs_embeds,
        attention_mask=attention_mask_t,
        cache_position=cache_position,
        past_key_values=None,
        position_ids=position_ids[0],
    )
    if mask is None:
        dtype = inputs_embeds.dtype
        mask = torch.full(
            (1, 1, input_ids_t.shape[1], input_ids_t.shape[1]),
            torch.finfo(dtype).min,
            dtype=dtype,
            device=input_ids_t.device,
        )
        mask = torch.triu(mask, diagonal=1)
    return (
        position_ids.detach().cpu().numpy().astype(np.int64),
        mask.detach().cpu().numpy().astype(np.float16),
    )


def _visual_select(input_ids: np.ndarray) -> np.ndarray:
    positions = np.where(input_ids == 151655)[0]
    select = np.zeros((1, input_ids.shape[0], positions.shape[0]), dtype=np.float16)
    select[0, positions, np.arange(positions.shape[0])] = 1.0
    return select


def _write_prompt_cache(model: torch.nn.Module, bddl_root: Path, output_dir: Path) -> tuple[int, int, int]:
    tasks = _libero_tasks(bddl_root)
    prompt_inputs = [(suite, task_id, task, *_build_prompt_input(model, task)) for suite, task_id, task in tasks]
    prompt_len = max(input_ids.shape[0] for _, _, _, input_ids, _ in prompt_inputs)
    pad_id = int(model.qwen_vl_interface.processor.tokenizer.pad_token_id)
    full_len = prompt_len + SEMANTIC_GENERATED_LEN

    cache_dir = output_dir / PROMPT_CACHE_DIR
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    index = []
    for suite, task_id, task, input_ids, attention_mask in prompt_inputs:
        padded_ids = np.full((prompt_len,), pad_id, dtype=np.int64)
        padded_mask = np.zeros((prompt_len,), dtype=np.int64)
        padded_ids[-input_ids.shape[0] :] = input_ids
        padded_mask[-attention_mask.shape[0] :] = attention_mask
        position_ids, attention_mask_4d = _prompt_position_and_mask(model, padded_ids, padded_mask)
        full_ids = np.full((full_len,), pad_id, dtype=np.int64)
        full_mask = np.zeros((full_len,), dtype=np.int64)
        full_ids[:prompt_len] = padded_ids
        full_mask[:prompt_len] = padded_mask
        full_mask[prompt_len:full_len] = 1
        full_position_ids, full_attention_mask_4d = _prompt_position_and_mask(model, full_ids, full_mask)
        digest = hashlib.sha256(task.encode("utf-8")).hexdigest()
        path = cache_dir / f"{digest}.npz"
        np.savez(
            path,
            prompt_input_ids=padded_ids[None],
            prompt_attention_mask=attention_mask_4d,
            prompt_position_ids=position_ids,
            prompt_visual_select=_visual_select(padded_ids),
            full_input_ids=full_ids[None],
            full_attention_mask=full_attention_mask_4d,
            full_position_ids=full_position_ids,
            full_visual_select=_visual_select(full_ids),
        )
        index.append(
            {
                "suite": suite,
                "task_id": task_id,
                "task": task,
                "sha256": digest,
                "path": f"{PROMPT_CACHE_DIR}/{path.name}",
                "token_len": int(input_ids.shape[0]),
                "prompt_len": int(prompt_len),
                "full_seq_len": int(full_len),
            }
        )

    (output_dir / "prompt_cache_index.json").write_text(json.dumps(index, indent=2) + "\n")
    return prompt_len, SEMANTIC_GENERATED_LEN, full_len


def _dummy_qwen_image_inputs(model: torch.nn.Module) -> tuple[torch.Tensor, torch.Tensor]:
    image = Image.fromarray(
        np.full((PROMPT_DUMMY_IMAGE_SIZE, PROMPT_DUMMY_IMAGE_SIZE, 3), 127, dtype=np.uint8),
        mode="RGB",
    )
    inputs = model.qwen_vl_interface.build_qwenvl_inputs(
        images=[[image, image]],
        instructions=["pick up the black bowl and place it on the plate"],
        prompt_suffix=model._semantic_prompt_suffix(),
    )
    return inputs["pixel_values"], inputs["image_grid_thw"]


def _write_manifest(
    model: torch.nn.Module,
    checkpoint: Path,
    base_vlm: Path,
    output_dir: Path,
    prompt_len: int,
    generated_len: int,
    full_seq_len: int,
) -> None:
    action_model = model.action_model
    manifest = {
        "model": MODEL_NAME,
        "package": PACKAGE_NAME,
        "checkpoint": str(checkpoint),
        "base_vlm": str(base_vlm),
        "task_suites": list(LIBERO_SUITES),
        "inputs": {
            "num_cameras": 2,
            "image_size": [224, 224],
            "state_dim": 0,
        },
        "qwen": {
            "prompt_len": int(prompt_len),
            "mode": "semantic_generation_reforward",
            "hidden_dim": int(model.qwen_vl_interface.model.config.hidden_size),
            "pixel_values_shape": list(QWEN_PIXEL_SHAPE),
            "image_grid_thw": [list(values) for values in QWEN_IMAGE_GRID_THW],
            "position_ids_shape": [3, 1, int(prompt_len)],
            "attention_mask_shape": [1, 1, int(prompt_len), int(prompt_len)],
            "visual_select_shape": [1, int(prompt_len), 128],
            "prompt_cache": PROMPT_CACHE_DIR,
            "image_resize": [PROMPT_DUMMY_IMAGE_SIZE, PROMPT_DUMMY_IMAGE_SIZE],
            "processor_resize": [QWEN_IMAGE_SIZE, QWEN_IMAGE_SIZE],
            "patch_size": 16,
            "temporal_patch_size": 2,
            "merge_size": 2,
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5],
            "output_scale": BACKBONE_OUTPUT_SCALE,
        },
        "semantic": {
            "generated_len": int(generated_len),
            "full_seq_len": int(full_seq_len),
            "decode_max_past_len": int(DECODE_MAX_PAST_LEN),
            "eos_token_id": int(model.qwen_vl_interface.processor.tokenizer.eos_token_id),
            "pad_token_id": int(model.qwen_vl_interface.processor.tokenizer.pad_token_id),
        },
        "action": {
            "horizon": int(action_model.action_horizon),
            "dim": int(action_model.action_dim),
            "num_inference_timesteps": int(action_model.num_inference_timesteps),
            "num_timestep_buckets": int(action_model.num_timestep_buckets),
            "do_sample": False,
            "sample_seed": 0,
            "initial_actions": "initial_actions.npz",
        },
        "loop": {
            "type": "flow_matching",
            "step_stage": "action_step",
            "stage": "action_loop",
            "steps": int(action_model.num_inference_timesteps),
            "timestep_buckets": [
                int((step / float(action_model.num_inference_timesteps)) * action_model.num_timestep_buckets)
                for step in range(int(action_model.num_inference_timesteps))
            ],
            "dt": 1.0 / float(action_model.num_inference_timesteps),
        },
        "onnx": {
            "semantic_prefill": "onnx/semantic_prefill.onnx",
            "semantic_decode_delta": "onnx/semantic_decode_delta.onnx",
            "semantic_reforward": "onnx/semantic_reforward.onnx",
            "action_loop": "onnx/action_loop.onnx",
        },
    }
    (output_dir / "export_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def _write_initial_actions(model: torch.nn.Module, output_dir: Path, dtype: torch.dtype) -> None:
    action_model = model.action_model
    generator = torch.Generator(device="cuda")
    generator.manual_seed(0)
    actions = torch.randn(
        (
            1,
            int(action_model.action_horizon),
            int(action_model.action_dim),
        ),
        dtype=dtype,
        device="cuda",
        generator=generator,
    )
    np.savez(output_dir / "initial_actions.npz", actions=actions.float().detach().cpu().numpy())


def _cache_arrays(output_dir: Path) -> dict[str, np.ndarray]:
    cache_path = sorted((output_dir / PROMPT_CACHE_DIR).glob("*.npz"))[0]
    cache = np.load(cache_path)
    return {name: cache[name] for name in cache.files}


def _export_semantic_prefill(model: torch.nn.Module, output_dir: Path) -> None:
    qwen = QwenSemanticPrefill(model.qwen_vl_interface.model).eval()
    onnx_dir = output_dir / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    cache = _cache_arrays(output_dir)
    input_ids = torch.from_numpy(cache["prompt_input_ids"]).to(device="cuda", dtype=torch.long)
    attention_mask = torch.from_numpy(cache["prompt_attention_mask"]).to(
        device="cuda",
        dtype=next(qwen.parameters()).dtype,
    )
    position_ids = torch.from_numpy(cache["prompt_position_ids"]).to(device="cuda", dtype=torch.long)
    visual_select = torch.from_numpy(cache["prompt_visual_select"]).to(
        device="cuda",
        dtype=next(qwen.parameters()).dtype,
    )
    pixel_values, _ = _dummy_qwen_image_inputs(model)
    pixel_values = pixel_values.to(device="cuda", dtype=next(qwen.parameters()).dtype)

    torch.onnx.export(
        qwen,
        (input_ids, attention_mask, position_ids, visual_select, pixel_values),
        str(onnx_dir / "semantic_prefill.onnx"),
        input_names=["input_ids", "attention_mask", "position_ids", "visual_select", "pixel_values"],
        output_names=["logits", *_cache_output_names("present")],
        opset_version=ONNX_OPSET,
        do_constant_folding=True,
    )


def _max_past_buffers(past_flat: tuple[torch.Tensor, ...]) -> dict[str, torch.Tensor]:
    buffers = {}
    for output_name, tensor in zip(_cache_output_names("present"), past_flat):
        full = torch.zeros(
            (tensor.shape[0], tensor.shape[1], DECODE_MAX_PAST_LEN, tensor.shape[3]),
            dtype=tensor.dtype,
            device=tensor.device,
        )
        full[:, :, : tensor.shape[2], :] = tensor
        buffers[output_name.replace("present", "past")] = full
    return buffers


def _decode_delta_attention_mask(input_ids: torch.Tensor, past_len: int) -> torch.Tensor:
    mask = torch.full(
        (1, 1, 1, DECODE_MAX_PAST_LEN + 1),
        torch.finfo(EXPORT_DTYPE).min,
        dtype=EXPORT_DTYPE,
        device=input_ids.device,
    )
    mask[:, :, :, :past_len] = 0
    mask[:, :, :, DECODE_MAX_PAST_LEN] = 0
    return mask


def _export_semantic_decode_delta(model: torch.nn.Module, output_dir: Path) -> None:
    prefill = QwenSemanticPrefill(model.qwen_vl_interface.model).eval()
    delta = QwenSemanticDecodeDelta(model.qwen_vl_interface.model).eval()
    onnx_dir = output_dir / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    cache = _cache_arrays(output_dir)
    input_ids = torch.from_numpy(cache["prompt_input_ids"]).to(device="cuda", dtype=torch.long)
    attention_mask = torch.from_numpy(cache["prompt_attention_mask"]).to(device="cuda", dtype=EXPORT_DTYPE)
    position_ids = torch.from_numpy(cache["prompt_position_ids"]).to(device="cuda", dtype=torch.long)
    visual_select = torch.from_numpy(cache["prompt_visual_select"]).to(device="cuda", dtype=EXPORT_DTYPE)
    full_position_ids = torch.from_numpy(cache["full_position_ids"]).to(device="cuda", dtype=torch.long)
    pixel_values, _ = _dummy_qwen_image_inputs(model)
    pixel_values = pixel_values.to(device="cuda", dtype=EXPORT_DTYPE)

    with torch.inference_mode():
        prefill_outputs = prefill(input_ids, attention_mask, position_ids, visual_select, pixel_values)
        next_token = torch.argmax(prefill_outputs[0], dim=-1, keepdim=True).to(dtype=torch.long)
        past_buffers = _max_past_buffers(tuple(output.detach() for output in prefill_outputs[1:]))

    cache_position = torch.tensor([input_ids.shape[1]], dtype=torch.long, device="cuda")
    decode_attention = _decode_delta_attention_mask(input_ids, int(cache_position.item()))
    decode_position = full_position_ids[:, :, input_ids.shape[1] : input_ids.shape[1] + 1]

    torch.onnx.export(
        delta,
        (
            next_token,
            decode_attention,
            cache_position,
            decode_position,
            *(past_buffers[name] for name in _cache_output_names("past")),
        ),
        str(onnx_dir / "semantic_decode_delta.onnx"),
        input_names=["input_ids", "attention_mask", "cache_position", "position_ids", *_cache_output_names("past")],
        output_names=["logits", *_cache_output_names("new")],
        opset_version=ONNX_OPSET,
        do_constant_folding=True,
    )


def _export_semantic_reforward(model: torch.nn.Module, output_dir: Path) -> None:
    qwen = QwenVlaBackbone(model.qwen_vl_interface).eval()
    onnx_dir = output_dir / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    cache = _cache_arrays(output_dir)
    input_ids = torch.from_numpy(cache["full_input_ids"]).to(device="cuda", dtype=torch.long)
    attention_mask = torch.from_numpy(cache["full_attention_mask"]).to(device="cuda", dtype=EXPORT_DTYPE)
    position_ids = torch.from_numpy(cache["full_position_ids"]).to(device="cuda", dtype=torch.long)
    visual_select = torch.from_numpy(cache["full_visual_select"]).to(device="cuda", dtype=EXPORT_DTYPE)
    pixel_values, _ = _dummy_qwen_image_inputs(model)
    pixel_values = pixel_values.to(device="cuda", dtype=EXPORT_DTYPE)

    torch.onnx.export(
        qwen,
        (input_ids, attention_mask, position_ids, visual_select, pixel_values),
        str(onnx_dir / "semantic_reforward.onnx"),
        input_names=["input_ids", "attention_mask", "position_ids", "visual_select", "pixel_values"],
        output_names=["last_hidden"],
        opset_version=ONNX_OPSET,
        do_constant_folding=True,
    )


def _export_action_loop(model: torch.nn.Module, output_dir: Path, full_seq_len: int) -> None:
    action_model = model.action_model.eval()
    wrapper = QwenVlaActionLoop(action_model).eval()
    onnx_dir = output_dir / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)

    hidden_dim = int(model.qwen_vl_interface.model.config.hidden_size)
    action_horizon = int(action_model.action_horizon)
    action_dim = int(action_model.action_dim)
    seq_len = full_seq_len
    last_hidden = torch.zeros((1, seq_len, hidden_dim), dtype=torch.float32, device="cuda")
    actions = torch.zeros((1, action_horizon, action_dim), dtype=torch.float32, device="cuda")

    torch.onnx.export(
        wrapper,
        (last_hidden, actions),
        str(onnx_dir / "action_loop.onnx"),
        input_names=["last_hidden", "actions"],
        output_names=["actions_out"],
        opset_version=ONNX_OPSET,
        do_constant_folding=True,
    )


def export_qwenvla(
    *,
    checkpoint: Path,
    base_vlm: Path,
    bddl_root: Path,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    os.environ["BASE_VLM"] = str(base_vlm)

    model = baseframework.from_pretrained(str(checkpoint)).to("cuda").eval()
    model.action_model.num_inference_timesteps = QWENVLA_INFERENCE_STEPS
    model.qwen_vl_interface.model.config._attn_implementation = "eager"
    model.qwen_vl_interface.model.config.text_config._attn_implementation = "eager"
    model.qwen_vl_interface.model.to(EXPORT_DTYPE)
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    shutil.copy2(checkpoint.parents[1] / "config.yaml", output_dir / "config.yaml")
    shutil.copy2(checkpoint.parents[1] / "dataset_statistics.json", output_dir / "dataset_statistics.json")
    _copy_qwen_assets(base_vlm, output_dir)
    prompt_len, generated_len, full_seq_len = _write_prompt_cache(model, bddl_root, output_dir)
    _write_initial_actions(model, output_dir, EXPORT_DTYPE)
    _write_manifest(
        model,
        checkpoint,
        base_vlm,
        output_dir,
        prompt_len,
        generated_len,
        full_seq_len,
    )
    _export_semantic_prefill(model, output_dir)
    _export_semantic_decode_delta(model, output_dir)
    _export_semantic_reforward(model, output_dir)
    _export_action_loop(model, output_dir, full_seq_len)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--base-vlm", type=Path, required=True)
    parser.add_argument("--libero-bddl-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    export_qwenvla(
        checkpoint=args.checkpoint,
        base_vlm=args.base_vlm,
        bddl_root=args.libero_bddl_root,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
