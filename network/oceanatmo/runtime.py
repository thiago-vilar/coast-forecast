"""Precisão compartilhada entre treino, avaliação e inferência."""
import torch


def amp_context(cfg, device):
    if not str(device).startswith("cuda") or cfg.train.amp_dtype == "off":
        return torch.autocast("cpu", enabled=False)
    dtype = torch.bfloat16 if cfg.train.amp_dtype == "bf16" else torch.float16
    return torch.autocast("cuda", dtype=dtype)


def validate_static_channels(saved, names, count):
    names = list(names)
    if len(names) != count or len(set(names)) != count:
        raise RuntimeError("nomes dos canais estáticos não correspondem ao stack produzido")
    if saved.get("static_channel_names") != names or saved.get("n_static_channels") != count:
        raise RuntimeError("checkpoint incompatível: nomes, ordem ou quantidade de canais estáticos divergem")
