"""``OceanAtmoForecastNet`` — rede acoplada oceano–atmosfera para chuva diária.

Espinha U-Net multiescala, memória temporal por ConvLSTM nas escalas
intermediárias, comunicação de longa distância por grafo latente apenas no
gargalo, e um ramo oceânico separado que **modula** a atmosfera por FiLM e
cross-attention em vez de ser concatenado a ela.

Decisões que o código materializa:

* **Multi-horizonte direto.** A cabeça prevê D0…D+8 de uma só vez, condicionada
  por um embedding de lead. A chuva prevista nunca é realimentada: com estado
  atmosférico incompleto (sem ``t``, três níveis) e domínio regional de fronteira
  aberta, o rollout autorregressivo compõe incoerência a cada passo.
* **Grafo só no gargalo.** Uma convolução 3×3 propaga 1 célula por camada, ou
  27,5 km; a advecção típica move ~1.300 km/dia, ou 47 células. Cobrir isso por
  profundidade exigiria ~47 camadas só para o transporte. A atenção sobre os
  ~500 nós do gargalo dá alcance global em um bloco.
* **Downsampling aprendido.** Convolução com stride 2, sem max-pooling; sem
  pooling temporal — quem integra o tempo é a recorrência.
* **Upsampling seguro.** As dimensões são ímpares em todas as escalas
  (241→121→61→31→16). O decoder interpola para o *tamanho* do skip, nunca por
  ``scale_factor=2``, ou 16→32 não casa com 31.
* **Softmax normaliza pesos da mistura e atenções.** A ocorrência usa Sigmoid;
  classes e excedências saem da mesma CDF, monótonas por construção.

Ablações são flags, não projetos paralelos: ``use_ocean``, ``use_graph`` e
``use_recurrence`` reproduzem os degraus B3→B4→B5→B6.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint


# --------------------------------------------------------------------------- blocos base
def norm(channels: int, groups: int = 8) -> nn.GroupNorm:
    """GroupNorm: batch de 1–2 com grade completa inviabiliza BatchNorm."""
    # GroupNorm exige divisibilidade. Isto permite varreduras de largura sem
    # transformar uma simples mudança de hiperparâmetro em erro de execução.
    n_groups = min(groups, channels)
    while channels % n_groups:
        n_groups -= 1
    return nn.GroupNorm(n_groups, channels)


class ResidualBlock(nn.Module):
    def __init__(self, channels: int, groups: int = 8, dilation: int = 1,
                 drop_path: float = 0.0):
        super().__init__()
        self.body = nn.Sequential(
            norm(channels, groups), nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation),
            norm(channels, groups), nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation),
        )
        self.drop_path = drop_path

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.body(x)
        if self.training and self.drop_path > 0.0:
            keep = 1.0 - self.drop_path
            mask = torch.rand(x.shape[0], 1, 1, 1, device=x.device) < keep
            out = out * mask / keep
        return x + out


class Downsample(nn.Module):
    """Redução por convolução com stride 2 — aprendida, não max-pooling."""

    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    """Interpolação bilinear para o *tamanho* alvo + conv 3×3.

    Evita o artefato de tabuleiro da convolução transposta e o desencontro de
    tamanho que ``scale_factor=2`` produziria em dimensões ímpares.
    """

    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, padding=1)

    def forward(self, x: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
        return self.conv(x)


# --------------------------------------------------------------------------- recorrência
class ConvLSTMCell(nn.Module):
    """Célula ConvLSTM. Sigmoid nos portões e tanh na memória são obrigatórios:
    é a semântica de portão que exige [0,1] e estado centrado em zero."""

    def __init__(self, cin: int, hidden: int, kernel: int = 3):
        super().__init__()
        self.hidden = hidden
        self.gates = nn.Conv2d(cin + hidden, 4 * hidden, kernel, padding=kernel // 2)
        nn.init.zeros_(self.gates.bias)
        with torch.no_grad():                    # bias do forget gate em 1: memória longa
            self.gates.bias[hidden:2 * hidden].fill_(1.0)

    def forward(self, x: torch.Tensor, state):
        h, c = state
        i, f, g, o = self.gates(torch.cat([x, h], 1)).chunk(4, dim=1)
        i, f, o = torch.sigmoid(i), torch.sigmoid(f), torch.sigmoid(o)
        c = f * c + i * torch.tanh(g)
        return o * torch.tanh(c), c


class ConvLSTM(nn.Module):
    def __init__(self, cin: int, hidden: int, kernel: int = 3):
        super().__init__()
        self.cell = ConvLSTMCell(cin, hidden, kernel)
        self.hidden = hidden

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        """``seq`` é [B, T, C, H, W]; devolve o estado oculto final [B, hidden, H, W]."""
        b, t, _, h, w = seq.shape
        state = (seq.new_zeros(b, self.hidden, h, w), seq.new_zeros(b, self.hidden, h, w))
        for k in range(t):
            state = self.cell(seq[:, k], state)
        return state[0]


# --------------------------------------------------------------------------- grafo latente
class LatentGraph(nn.Module):
    """Passagem de mensagens sobre os nós do gargalo.

    Arestas locais = convolução 3×3 (a vizinhança imediata da grade).
    Arestas remotas = atenção multi-cabeça sobre todos os nós, com codificação
    posicional senoidal fixa sobre a grade normalizada. Não é uma malha esférica
    GraphCast, nem há viés geodésico aprendido nesta versão.
    """

    def __init__(self, channels: int, blocks: int = 6, heads: int = 8,
                 groups: int = 8, drop: float = 0.0):
        super().__init__()
        self.blocks = nn.ModuleList()
        for _ in range(blocks):
            self.blocks.append(nn.ModuleDict({
                "local": nn.Sequential(norm(channels, groups), nn.SiLU(),
                                       nn.Conv2d(channels, channels, 3, padding=1)),
                "ln": nn.LayerNorm(channels),
                "attn": nn.MultiheadAttention(channels, heads, dropout=drop,
                                              batch_first=True),
                "ff": nn.Sequential(nn.LayerNorm(channels),
                                    nn.Linear(channels, 2 * channels), nn.SiLU(),
                                    nn.Linear(2 * channels, channels)),
            }))
        self.pos = None
        self.pos_shape = None

    def _positional(self, h: int, w: int, channels: int, device) -> torch.Tensor:
        if self.pos is not None and self.pos_shape == (h, w, channels):
            return self.pos.to(device)
        ys = torch.linspace(-1, 1, h, device=device)
        xs = torch.linspace(-1, 1, w, device=device)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        feats = [gy, gx]
        for k in range(1, channels // 4 + 1):
            feats += [torch.sin(k * math.pi * gy), torch.cos(k * math.pi * gx)]
        pos = torch.stack(feats, -1).reshape(h * w, -1)[:, :channels]
        if pos.shape[1] < channels:
            pos = F.pad(pos, (0, channels - pos.shape[1]))
        self.pos = pos
        self.pos_shape = (h, w, channels)
        return pos

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        pos = self._positional(h, w, c, x.device).unsqueeze(0)
        for block in self.blocks:
            x = x + block["local"](x)
            tokens = x.flatten(2).transpose(1, 2) + pos           # [B, N, C]
            q = block["ln"](tokens)
            attended, _ = block["attn"](q, q, q, need_weights=False)
            tokens = tokens + attended
            tokens = tokens + block["ff"](tokens)
            x = tokens.transpose(1, 2).reshape(b, c, h, w)
        return x


# --------------------------------------------------------------------------- oceano
class MaskedConv2d(nn.Module):
    """Convolução parcial: normaliza pela fração válida sob o kernel.

    Sem isto, ``NaN -> 0`` sem máscara contamina a costa com zeros que a rede lê
    como água muito fria.
    """

    def __init__(self, cin: int, cout: int, kernel: int = 3, stride: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, kernel, stride=stride, padding=kernel // 2,
                              bias=False)
        self.bias = nn.Parameter(torch.zeros(cout))
        self.register_buffer("ones", torch.ones(1, 1, kernel, kernel))
        self.stride, self.pad = stride, kernel // 2

    def forward(self, x: torch.Tensor, mask: torch.Tensor):
        out = self.conv(x * mask)
        with torch.no_grad():
            weight = F.conv2d(mask, self.ones, stride=self.stride, padding=self.pad)
            scale = self.ones.numel() / weight.clamp(min=1e-6)
            new_mask = (weight > 0).float()
        out = (out * scale + self.bias.view(1, -1, 1, 1)) * new_mask
        return out, new_mask


class OceanEncoder(nn.Module):
    """Codifica 12 meses de ORAS5 num mapa latente e num vetor de contexto."""

    def __init__(self, cin: int, channels: tuple[int, ...], out_channels: int,
                 groups: int = 8):
        super().__init__()
        self.stages = nn.ModuleList()
        prev = cin
        for k, ch in enumerate(channels):
            self.stages.append(MaskedConv2d(prev, ch, 3, stride=1 if k == 0 else 2))
            prev = ch
        self.act = nn.SiLU()
        self.project = nn.Conv2d(prev, out_channels, 1)
        self.age = nn.Sequential(nn.Linear(1, 32), nn.SiLU(), nn.Linear(32, out_channels))
        self.temporal = nn.MultiheadAttention(out_channels, 4, batch_first=True)
        self.query = nn.Parameter(torch.randn(1, 1, out_channels) * 0.02)

    def forward(self, ocean: torch.Tensor, mask: torch.Tensor, ages: torch.Tensor,
                size: tuple[int, int]):
        """Máscara [B,T,1,H,W] dinâmica ou [B,1,H,W] estática; idade em dias."""
        b, t = ocean.shape[:2]
        x = ocean.flatten(0, 1)
        m = mask.flatten(0, 1) if mask.ndim == 5 else mask.repeat_interleave(t, dim=0)
        availability = (m.sum(dim=(1, 2, 3)) > 0).reshape(b, t).any(dim=1)
        for stage in self.stages:
            x, m = stage(x, m)
            x = self.act(x)
        x = self.project(x)
        x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
        m = F.interpolate(m, size=size, mode="nearest")
        age = self.age(ages.reshape(b * t, 1) / 365.0).view(b * t, -1, 1, 1)
        x = (x + age) * m
        x = x.view(b, t, x.shape[1], *size)
        m = m.view(b, t, 1, *size)
        pooled = x.sum(dim=(3, 4)) / m.sum(dim=(3, 4)).clamp(min=1.0)   # [B, T, C]
        ctx, _ = self.temporal(self.query.expand(b, -1, -1), pooled, pooled,
                               need_weights=False)
        latent = x.mean(dim=1)                                         # [B, C, h, w]
        return latent, ctx.squeeze(1) * availability[:, None]           # mapa, vetor


class OceanCoupling(nn.Module):
    """FiLM + cross-attention. O gate começa em zero: no passo 0 a rede é a
    atmosfera pura, e o oceano precisa *conquistar* influência pelo gradiente."""

    def __init__(self, atmo_channels: int, ocean_channels: int, heads: int = 4):
        super().__init__()
        self.film = nn.Sequential(nn.Linear(ocean_channels, 2 * atmo_channels))
        nn.init.zeros_(self.film[0].weight)
        nn.init.zeros_(self.film[0].bias)
        self.to_q = nn.Conv2d(atmo_channels, atmo_channels, 1)
        self.kv = nn.Conv2d(ocean_channels, 2 * atmo_channels, 1, bias=False)
        self.attn = nn.MultiheadAttention(atmo_channels, heads, batch_first=True)
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, atmo: torch.Tensor, ocean_map: torch.Tensor,
                ocean_vec: torch.Tensor) -> torch.Tensor:
        b, c, h, w = atmo.shape
        gamma, beta = self.film(ocean_vec).chunk(2, dim=-1)
        out = atmo * (1 + gamma.view(b, c, 1, 1)) + beta.view(b, c, 1, 1)

        q = self.to_q(out).flatten(2).transpose(1, 2)
        om = F.interpolate(ocean_map, size=(h, w), mode="bilinear", align_corners=False)
        k, v = self.kv(om).chunk(2, dim=1)
        k = k.flatten(2).transpose(1, 2)
        v = v.flatten(2).transpose(1, 2)
        attended, _ = self.attn(q, k, v, need_weights=False)
        attended = attended.transpose(1, 2).reshape(b, c, h, w)
        return out + torch.tanh(self.gate) * attended


# --------------------------------------------------------------------------- cabeça
class MultiHorizonHead(nn.Module):
    """Prediz os parâmetros da distribuição para todos os leads de uma vez.

    Saída por pixel e lead: 1 logit de ocorrência + K pesos + K formas + K escalas.
    """

    def __init__(self, cin: int, n_leads: int, components: int, hidden: int = 128,
                 groups: int = 8):
        super().__init__()
        self.n_leads = n_leads
        self.components = components
        self.lead_embed = nn.Embedding(n_leads, 2 * hidden)
        nn.init.zeros_(self.lead_embed.weight)
        self.stem = nn.Sequential(nn.Conv2d(cin, hidden, 3, padding=1),
                                  norm(hidden, groups), nn.SiLU(),
                                  ResidualBlock(hidden, groups),
                                  ResidualBlock(hidden, groups))
        self.out = nn.Conv2d(hidden, 1 + 3 * components, 1)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        b = feats.shape[0]
        x = self.stem(feats)
        leads = torch.arange(self.n_leads, device=feats.device)
        gamma, beta = self.lead_embed(leads).chunk(2, dim=-1)          # [L, hidden]
        outputs = []
        for l in range(self.n_leads):
            g = gamma[l].view(1, -1, 1, 1)
            bta = beta[l].view(1, -1, 1, 1)
            outputs.append(self.out(x * (1 + g) + bta))
        return torch.stack(outputs, dim=1)                             # [B, L, P, H, W]


# --------------------------------------------------------------------------- rede
class OceanAtmoForecastNet(nn.Module):
    """Rede completa. Consulte ``forward`` para o contrato de entrada/saída."""

    def __init__(self, cfg, n_atmo_channels: int, n_ocean_channels: int,
                 n_static_channels: int, target_slices: tuple[slice, slice]):
        super().__init__()
        m = cfg.model
        self.cfg = cfg
        self.target_slices = target_slices
        self.n_leads = len(cfg.data.lead_days)
        self.use_ocean = m.use_ocean
        self.use_graph = m.use_graph
        self.use_recurrence = m.use_recurrence
        ch = m.encoder_channels
        g = m.norm_groups

        cin = n_atmo_channels + n_static_channels + 4                  # + calendário
        self.stem = nn.Sequential(nn.Conv2d(cin, ch[0], 3, padding=1),
                                  norm(ch[0], g), nn.SiLU(),
                                  ResidualBlock(ch[0], g, drop_path=m.stochastic_depth))
        self.down = nn.ModuleList()
        self.stage = nn.ModuleList()
        for k in range(1, len(ch)):
            self.down.append(Downsample(ch[k - 1], ch[k]))
            dil = 2 if k in (2, 3) else 1
            self.stage.append(nn.Sequential(
                ResidualBlock(ch[k], g, dilation=1, drop_path=m.stochastic_depth),
                ResidualBlock(ch[k], g, dilation=dil, drop_path=m.stochastic_depth)))

        # ramo lento: mesmo stem, pesos próprios, entra somando no gargalo
        self.slow_proj = nn.Sequential(nn.Conv2d(cin, ch[2], 3, stride=4, padding=1),
                                       norm(ch[2], g), nn.SiLU(),
                                       nn.Conv2d(ch[2], ch[-1], 3, stride=4, padding=1))
        self.slow_lstm = ConvLSTM(ch[-1], ch[-1]) if m.use_recurrence else None

        self.lstm = nn.ModuleList()
        self.lstm_scales = list(m.convlstm_scales)
        for scale, hidden in zip(m.convlstm_scales, m.convlstm_hidden):
            self.lstm.append(ConvLSTM(ch[scale], hidden) if m.use_recurrence
                             else nn.Conv2d(ch[scale], hidden, 1))
        self.lstm_hidden = dict(zip(m.convlstm_scales, m.convlstm_hidden))

        bott = m.convlstm_hidden[-1]
        self.graph = (LatentGraph(bott, m.graph_blocks, groups=g, drop=m.dropout)
                      if m.use_graph else nn.Identity())
        self.ocean = (OceanEncoder(n_ocean_channels, m.ocean_channels_enc,
                                   m.ocean_latent_channels, g)
                      if m.use_ocean else None)
        self.coupling = (OceanCoupling(bott, m.ocean_latent_channels)
                         if m.use_ocean else None)

        self.up = nn.ModuleList()
        self.merge = nn.ModuleList()
        dec = list(ch[:-1])[::-1]                                    # [256,192,128,64]
        prev = bott
        skip_channels = []
        for k in range(len(ch) - 2, -1, -1):
            skip_channels.append(self.lstm_hidden.get(k, ch[k]))
        for cout, cskip in zip(dec, skip_channels):
            self.up.append(Upsample(prev, cout))
            self.merge.append(nn.Sequential(nn.Conv2d(cout + cskip, cout, 3, padding=1),
                                            norm(cout, g), nn.SiLU(),
                                            ResidualBlock(cout, g)))
            prev = cout
        self.head = MultiHorizonHead(prev, self.n_leads, m.mixture_components, groups=g)

    # ---------------------------------------------------------------- encoder
    def _encode_frame(self, x: torch.Tensor) -> list[torch.Tensor]:
        feats = [self.stem(x)]
        for down, stage in zip(self.down, self.stage):
            feats.append(stage(down(feats[-1])))
        return feats

    def forward(self, batch: dict, use_checkpoint: bool = False) -> torch.Tensor:
        """Devolve os parâmetros brutos da distribuição.

        Entradas esperadas em ``batch``:
          ``x_fast``  [B, T, C, H, W]   ``x_slow``  [B, S, C, H, W]
          ``x_ocean`` [B, M, Co, H, W]  ``x_static`` [B, Cs, H, W]
          ``calendar`` [B, 4]           ``ocean_age_days`` [B, M]
          ``ocean_input_mask`` [B, 1, H, W]

        Saída: ``[B, L, 1 + 3K, Ht, Wt]`` — parâmetros por lead e pixel do alvo.
        """
        fast = batch["x_fast"]
        b, t, _, h, w = fast.shape
        static = batch["x_static"]
        cal = batch["calendar"].view(b, -1, 1, 1).expand(-1, -1, h, w)
        const = torch.cat([static, cal], dim=1)

        low_feats: list[list[torch.Tensor]] = [[] for _ in self.lstm_scales]
        skips_last: list[torch.Tensor] = []
        for k in range(t):
            frame = torch.cat([fast[:, k], const], dim=1)
            feats = (grad_checkpoint(self._encode_frame, frame, use_reentrant=False)
                     if use_checkpoint and self.training else self._encode_frame(frame))
            for j, scale in enumerate(self.lstm_scales):
                low_feats[j].append(feats[scale])
            if k == t - 1:
                skips_last = feats

        # recorrência (ou projeção 1×1 quando desligada, para a ablação B3)
        states = []
        for j, module in enumerate(self.lstm):
            seq = torch.stack(low_feats[j], dim=1)
            states.append(module(seq) if self.use_recurrence else module(seq[:, -1]))

        bottleneck = states[-1]

        # ramo lento
        slow = batch["x_slow"]
        s = slow.shape[1]
        slow_in = torch.cat([slow.flatten(0, 1),
                             const.repeat_interleave(s, dim=0)], dim=1)
        slow_feat = self.slow_proj(slow_in)
        slow_feat = F.interpolate(slow_feat, size=bottleneck.shape[-2:],
                                  mode="bilinear", align_corners=False)
        slow_feat = slow_feat.view(b, s, *slow_feat.shape[1:])
        slow_state = (self.slow_lstm(slow_feat) if self.use_recurrence
                      else slow_feat.mean(dim=1))
        if slow_state.shape[1] == bottleneck.shape[1]:
            bottleneck = bottleneck + slow_state

        # acoplamento oceânico
        if self.use_ocean and self.ocean is not None:
            omap, ovec = self.ocean(batch["x_ocean"],
                                    batch.get("ocean_time_valid", batch["ocean_input_mask"]),
                                    batch["ocean_age_days"], bottleneck.shape[-2:])
            bottleneck = self.coupling(bottleneck, omap, ovec)

        bottleneck = self.graph(bottleneck)

        # decoder com skips: escalas com recorrência usam o estado; as demais, o último frame
        x = bottleneck
        scale_index = list(range(len(self.up)))                    # 0..3 -> escalas 3,2,1,0
        for i, (up, merge) in enumerate(zip(self.up, self.merge)):
            level = len(self.cfg.model.encoder_channels) - 2 - i
            skip = (states[self.lstm_scales.index(level)]
                    if (self.use_recurrence and level in self.lstm_scales)
                    else (states[self.lstm_scales.index(level)]
                          if level in self.lstm_scales else skips_last[level]))
            x = up(x, skip.shape[-2:])
            x = merge(torch.cat([x, skip], dim=1))

        ys, xs = self.target_slices
        x = x[:, :, ys, xs].contiguous()
        return self.head(x)


class AtmoConvUNet(OceanAtmoForecastNet):
    """Baseline neural B4: mesma espinha, sem oceano e sem grafo."""

    def __init__(self, cfg, *args, **kwargs):
        cfg = cfg.with_(model=type(cfg.model)(**{**cfg.model.__dict__,
                                                 "use_ocean": False,
                                                 "use_graph": False}))
        super().__init__(cfg, *args, **kwargs)


def build_model(cfg, n_atmo: int, n_ocean: int, n_static: int,
                target_slices: tuple[slice, slice]) -> OceanAtmoForecastNet:
    model = OceanAtmoForecastNet(cfg, n_atmo, n_ocean, n_static, target_slices)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    model.param_count = {"total": total, "trainable": trainable}
    return model
