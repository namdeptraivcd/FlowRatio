"""Small helpers around the diffusers SD3 transformer (RF convention: x_t = (1 - t) x_0 + t x_T, t = 1 is noise)."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import torch

MODEL = "stabilityai/stable-diffusion-3-medium-diffusers"
REVISION = "ea42f8cef0f178587cf766dc8129abd379c90671"
LORA_TARGETS = ["attn.add_k_proj", "attn.add_q_proj", "attn.add_v_proj", "attn.to_add_out",
                "attn.to_k", "attn.to_out.0", "attn.to_q", "attn.to_v",
                "attn2.to_k", "attn2.to_out.0", "attn2.to_q", "attn2.to_v"]


def load_pipeline(model, revision, device, *, local_files_only=False, dtype=torch.bfloat16):
    from . import flux
    if model == flux.MODEL:
        from diffusers import FluxPipeline as Pipeline
    else:
        from diffusers import StableDiffusion3Pipeline as Pipeline

    pipe = Pipeline.from_pretrained(
        model, revision=revision, torch_dtype=dtype, local_files_only=local_files_only)
    # Component configs can leave nested weights at their declared dtype.
    return pipe.to(device=device, dtype=dtype)


def velocity(transformer, x, t, prompt_embeds, pooled, dtype):
    """v(x_t, t, c); timestep 1000 t kept in float32 (in bf16, 1000 t would be rounded to multiples of 4)."""
    return transformer(hidden_states=x.to(dtype), timestep=(t * 1000.0).float(), encoder_hidden_states=prompt_embeds.to(dtype),
                       pooled_projections=pooled.to(dtype), return_dict=False)[0]


@contextmanager
def adapters_disabled(transformer):
    """Reference = base weights: run with every LoRA adapter switched off."""
    transformer.disable_adapters()
    try:
        yield
    finally:
        transformer.enable_adapters()


def local_lora_kwargs(path):
    """Pass an explicit filename for local LoRAs so Diffusers can load offline."""
    path = Path(path)
    if path.is_file():
        return {"weight_name": path.name, "local_files_only": True}
    for filename in ("pytorch_lora_weights.safetensors", "pytorch_lora_weights.bin"):
        if (path / filename).is_file():
            return {"weight_name": filename, "local_files_only": True}
    return {}


def load_lora_into(transformer, path: str, adapter_name: str):
    from diffusers import FluxTransformer2DModel, StableDiffusion3Pipeline
    from diffusers.utils import convert_unet_state_dict_to_peft
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    if isinstance(transformer, FluxTransformer2DModel):
        from safetensors.torch import load_file
        weights = load_file(str(Path(path) / "pytorch_lora_weights.safetensors"))
        state = {k.removeprefix("transformer."): v for k, v in weights.items()}
        expected = get_peft_model_state_dict(transformer, adapter_name=adapter_name)
        if state.keys() != expected.keys():
            raise ValueError(f"Incomplete FLUX LoRA in {path}")
        result = set_peft_model_state_dict(transformer, state, adapter_name=adapter_name)
        if result.unexpected_keys:
            raise ValueError(f"Unexpected FLUX weights: {result.unexpected_keys[:3]}")
        return
    sd = StableDiffusion3Pipeline.lora_state_dict(path, **local_lora_kwargs(path))
    sd = sd[0] if isinstance(sd, tuple) else sd
    sd = convert_unet_state_dict_to_peft({k.replace("transformer.", ""): v for k, v in sd.items()
                                          if k.startswith("transformer.")})
    res = set_peft_model_state_dict(transformer, sd, adapter_name=adapter_name)
    unexpected = getattr(res, "unexpected_keys", None)
    assert not unexpected, f"unexpected LoRA keys: {unexpected[:5]}"


def deploy_grid(steps: int, shift: float = 3.0):
    """sigmas[:-1] of FlowMatchEulerDiscreteScheduler(shift).set_timesteps(steps): the states the sampler visits."""
    from diffusers import FlowMatchEulerDiscreteScheduler
    sch = FlowMatchEulerDiscreteScheduler(shift=shift)
    sch.set_timesteps(steps)
    return [float(s) for s in sch.sigmas[:-1]]
