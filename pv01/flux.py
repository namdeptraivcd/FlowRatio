"""FLUX.1-dev adapters for our image-grid noise, velocity and checkpoint conventions."""
from __future__ import annotations

import torch

MODEL = "black-forest-labs/FLUX.1-dev"
REVISION = "45d95c497444bbaebe766e1528792fc9158c0c3a"
GUIDANCE = 1.0
LORA_TARGETS = ["attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0",
                "attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj", "attn.to_add_out"]


def pack(x):
    from diffusers import FluxPipeline
    b, channels, height, width = x.shape
    if height % 2 or width % 2:
        raise ValueError("FLUX needs even latent grid dimensions")
    return FluxPipeline._pack_latents(x.contiguous(), b, channels, height, width)


def unpack(tokens, height, width):
    from diffusers import FluxPipeline
    # The caller supplies latent grid dimensions, already divided by the VAE scale.
    return FluxPipeline._unpack_latents(tokens, height, width, vae_scale_factor=1)


@torch.no_grad()
def encode(pipe, prompts, device, length):
    pe, pooled, _ = pipe.encode_prompt(prompt=prompts, prompt_2=None, device=device,
                                       num_images_per_prompt=1, max_sequence_length=length)
    return pe, pooled


def velocity(transformer, x, t, prompt_embeds, pooled, dtype):
    """Keep the loss on the unpacked grid. FLUX rescales normalized time internally."""
    from diffusers import FluxPipeline
    batch, _, height, width = x.shape
    image_ids = FluxPipeline._prepare_latent_image_ids(batch, height // 2, width // 2, x.device, dtype)
    text_ids = torch.zeros(prompt_embeds.shape[1], 3, dtype=dtype, device=x.device)
    result = transformer(hidden_states=pack(x.to(dtype)), timestep=t,
                         guidance=torch.full_like(t, GUIDANCE), img_ids=image_ids, txt_ids=text_ids,
                         encoder_hidden_states=prompt_embeds.to(dtype), pooled_projections=pooled.to(dtype),
                         return_dict=False)[0]
    return unpack(result, height, width)
