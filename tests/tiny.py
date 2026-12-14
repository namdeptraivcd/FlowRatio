"""Tiny random SD3 pipeline (no text encoders) + fake text encoder, for CPU smoke tests."""
import zlib

import torch

CFG = dict(sample_size=8, patch_size=2, in_channels=16, num_layers=2, attention_head_dim=8, num_attention_heads=2,
           joint_attention_dim=32, caption_projection_dim=16, pooled_projection_dim=16, out_channels=16,
           pos_embed_max_size=16, qk_norm="rms_norm", dual_attention_layers=[0])


def tiny_pipe():
    from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler, SD3Transformer2DModel, StableDiffusion3Pipeline
    torch.manual_seed(0)
    tr = SD3Transformer2DModel(**CFG)
    vae = AutoencoderKL(in_channels=3, out_channels=3, down_block_types=["DownEncoderBlock2D"] * 4,
                        up_block_types=["UpDecoderBlock2D"] * 4, block_out_channels=[8, 8, 8, 8], layers_per_block=1,
                        latent_channels=16, norm_num_groups=4, sample_size=64, shift_factor=0.0609, scaling_factor=1.5305)
    return StableDiffusion3Pipeline(transformer=tr, scheduler=FlowMatchEulerDiscreteScheduler(shift=3.0), vae=vae,
                                    text_encoder=None, tokenizer=None, text_encoder_2=None, tokenizer_2=None,
                                    text_encoder_3=None, tokenizer_3=None)


def fake_encode(prompts, L=10):
    pe, po = [], []
    for p in prompts:
        g = torch.Generator().manual_seed(zlib.crc32(p.encode()))
        pe.append(torch.randn(L, 32, generator=g))
        po.append(torch.randn(16, generator=g))
    return torch.stack(pe), torch.stack(po)
