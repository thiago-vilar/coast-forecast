"""Painel textual auditável: configuração real separada de métricas medidas."""
from __future__ import annotations

from dataclasses import asdict
import json
import math
from pathlib import Path
import textwrap

from config import (ATMO_CHANNELS, LEVEL_VARS, OCEAN_CHANNELS, PRESSURE_LEVELS,
                    RAIN_CLASS_NAMES, RAIN_CLASS_BOUNDARIES_MM,
                    RAIN_DISTRIBUTION_CONTRACT, SURFACE_VARS)


def json_safe(value):
    """JSON estrito: score não estimável vira null, nunca zero nem NaN não padrão."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):
        return json_safe(value.item())
    return value


def write_report(path: Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(json_safe(payload), ensure_ascii=False, indent=2,
                              allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def number(value, digits=4):
    if value is None or not math.isfinite(float(value)):
        return "N/E"
    return f"{float(value):.{digits}f}"


def section(title):
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)


def rows(items):
    for label, value in items:
        lines = textwrap.wrap(str(value), width=75, break_long_words=False) or [""]
        print(f"{label:<22} | {lines[0]}")
        for line in lines[1:]:
            print(f"{'':22} | {line}")


def architecture_rows(cfg):
    h, w = cfg.domain.context_shape()
    layers = []
    for i, ch in enumerate(cfg.model.encoder_channels):
        if i:
            h, w = (h + 1) // 2, (w + 1) // 2
        layers.append((f"Encoder escala {i}",
            f"{ch} canais x {h} x {w}; conv 3x3; stride {1 if i == 0 else 2}; "
            f"GroupNorm + SiLU + residual; dilatacao extra {2 if i in (2,3) else 1}"))
    return layers


def technical_payload(cfg, param_count=None):
    return {
        "label_contract_id": RAIN_DISTRIBUTION_CONTRACT,
        "classes_mm_24h": list(RAIN_CLASS_NAMES),
        "class_boundaries_mm": list(RAIN_CLASS_BOUNDARIES_MM),
        "atmospheric_variables": SURFACE_VARS + LEVEL_VARS,
        "atmospheric_channels": ATMO_CHANNELS, "ocean_channels": OCEAN_CHANNELS,
        "domain": asdict(cfg.domain), "data": asdict(cfg.data),
        "model": asdict(cfg.model), "training": asdict(cfg.train), "split": asdict(cfg.split),
        "parameters": param_count,
        "architecture": dict(architecture_rows(cfg)),
        "caveats": ["ERA5/ORAS5 diarios/mensais: hindcast; disponibilidade em tempo real nao certificada",
                    "grade de 0.25 grau, nao previsao validada em escala de bairro",
                    "acuracia global nao garante deteccao de chuva rara nem habilidade em D+8",
                    "DDP bloqueado; CUDA/24GB dependem de benchmark no ambiente autorizado"],
    }


def print_technical_panel(cfg, param_count=None):
    d, m, t = cfg.data, cfg.model, cfg.train
    from .data_loader import static_channel_names
    static_names = static_channel_names(cfg)
    section("PAINEL TECNICO | OceanAtmoForecastNet | contrato " + RAIN_DISTRIBUTION_CONTRACT)
    rows([
        ("Rotulagem", "tp ERA5 (m) x 1000 = mm/24h, dia civil UTC-03; valores NAO arredondados"),
        ("Classes 0 a 5", "; ".join(f"C{i}: {name} mm" for i, name in enumerate(RAIN_CLASS_NAMES))),
        ("Validade", "NaN, Inf e chuva negativa excluidos da loss/metricas; classe invalida=-1"),
        ("Regressao", f"hurdle: massa seca em 0; ramo molhado 1 + mistura {m.mixture_family} de K={m.mixture_components}"),
        ("Chuvisco <1", "censurado em zero para NLL/CRPS; valor bruto preservado para MAE/RMSE"),
        ("Exatamente 1 mm", "classe C1; densidade avaliada em excesso epsilon=1e-6 mm; nao arredonda o alvo"),
        ("Classificacao", "argmax das seis probabilidades derivadas da mesma CDF; nao ha cabeca desconectada"),
        ("Leads", f"{d.lead_days}; D0=[D,D+1), D+8=[D+8,D+9). Fim do ultimo acumulado: 216h para D0..8"),
        ("ERA5 superficie", ", ".join(SURFACE_VARS) + " (continente e oceano)"),
        ("ERA5 niveis", f"{', '.join(LEVEL_VARS)} em {PRESSURE_LEVELS} hPa; total {len(ATMO_CHANNELS)} canais"),
        ("ORAS5", ", ".join(OCEAN_CHANNELS) + f"; ramo {'ativo' if m.use_ocean else 'desligado (ablacao)'}"),
        ("Uso oceano", "mascara fisica separada + validade por mes; convolucao parcial; idade; atencao temporal; FiLM e cross-attention"),
        ("Janelas", f"rapida {d.history_days} dias ate D-1; lenta alcance {d.slow_days} dias em blocos {d.slow_block_days}; disjunta={d.slow_disjoint}"),
        ("Causalidade ORAS5", f"{d.ocean_months} meses encerrados; atraso adicional {d.ocean_extra_lag_months} meses. Publicacao real requer contrato externo"),
        ("Normalizacao", "mediana e IQR mensais por canal, somente treino; amostra estratificada por ano/dia; log1p(tp mm) e CAPE"),
        ("Invariantes", f"{len(static_names)} canais: {', '.join(static_names)}"),
        ("Contexto/alvo", f"{cfg.domain.context_shape()} / {cfg.domain.target_shape()}; parametros: {param_count or 'nao contados nesta chamada'}"),
    ])
    section("REDE | CAMADAS, ATIVACOES E ACOPLAMENTO")
    rows(architecture_rows(cfg) + [
        ("ConvLSTM", f"ativo={m.use_recurrence}; escalas {m.convlstm_scales}; hidden {m.convlstm_hidden}; kernel3; sigmoid nos portoes, tanh na memoria"),
        ("Ramo lento", "duas conv3 stride4; projecao ao gargalo; ConvLSTM (ou media se ablacao)"),
        ("Grafo latente", f"ativo={m.use_graph}; {m.graph_blocks} blocos locais conv3 + atencao global 8 cabecas + FF/LayerNorm; posicao senoidal fixa; NAO malha GraphCast"),
        ("Encoder oceanico", f"larguras {m.ocean_channels_enc}; strides 1,2,...; latent={m.ocean_latent_channels}; atencao temporal 4 cabecas"),
        ("Decoder", "bilinear para tamanho exato dos skips + conv3/residual; sem ConvTranspose ou max-pooling; crop antes da cabeca"),
        ("Cabeca", f"128 canais, conv3/residuais, embedding de lead, conv1; {len(d.lead_days)} x {1+3*m.mixture_components} parametros por celula"),
        ("Softmax", "nos K pesos da mistura e nas atencoes; sigmoid na ocorrencia; softplus garante formas/escalas positivas"),
        ("Probabilidades", "excedencias monotonas pela CDF; seis probabilidades somam 1; media prevista e probabilidades sao produtos distintos"),
        ("Inicializacao", "PyTorch por camada; forget bias=1; FiLM/gate oceanico/embeddings lead inicialmente zero; pesos aprendidos por backprop"),
        ("Regularizacao", f"dropout de atencao={m.dropout}; stochastic depth={m.stochastic_depth}; GroupNorm grupos-alvo={m.norm_groups}"),
    ])
    section("TREINO | PESOS, OTIMIZADOR E ESTADO SALVO")
    rows([
        ("Otimizador", f"AdamW lr={t.learning_rate}, betas={t.betas}, weight_decay={t.weight_decay}; clipping L2={t.grad_clip_norm}"),
        ("Scheduler", f"warmup {t.warmup_fraction:.0%} + cosseno ate lr={t.min_lr}; ultimo LR pertence ao registro medido abaixo"),
        ("Execucao", f"batch={t.batch_size}, acumula={t.accumulation_steps}, batch efetivo={t.batch_size*t.accumulation_steps}; workers={t.num_workers}; cache/store={d.cache_bytes} bytes; precisao pedida={t.amp_dtype}; CPU executa FP32"),
        ("Loss", f"{t.w_nll} NLL + {t.w_exceedance} BCE excedencia + {t.w_soft_fss} FSS suave + {t.w_gradient} gradiente + {t.w_rps} RPS"),
        ("Pesos espaciais", f"loss regional terra+mar ponderada por cos(lat), + {t.lambda_land} componente terra, + {t.lambda_rmr} RMR; validade excluida dos denominadores"),
        ("CDF Gamma", "NLL tem gradiente completo; auxiliares CDF sem derivada de shape (gammainc); lognormal permite derivada completa"),
        ("Selecao", f"minimo {t.monitor_metric} de validacao com EMA; paciencia={t.early_stopping_patience}; maximo={t.epochs} epocas; EMA={t.ema_decay}"),
        ("Checkpoints", f"best_{t.monitor_metric}.pt + last.pt + ultimas {t.keep_last_checkpoints} epocas/passos; modelo, EMA, AdamW, scheduler, AMP, RNG, early stopping, config e IDs"),
        ("Continuidade", f"snapshots a cada {t.checkpoint_every_steps} updates; retomada apenas de epoca COMPLETA. Interrupcao repete epoca; step_* nao retoma treino"),
        ("Integridade", "SHA-256 antes da carga; checkpoints confiaveis apenas; stats/mascaras/contrato devem casar; pesos antigos de 0.1 mm incompativeis"),
        ("Splits", f"rolling-origin {len(cfg.split.folds)} dobras; embargo {cfg.split.embargo_days} dias em cada ponta do split; calibracao {cfg.split.calibration_years}; teste {cfg.split.blind_test_years}"),
        ("Metricas", "MAE/RMSE mm; CRPS empirico amostrado; RPS; Brier; CSI/ETS/POD/FAR/bias; FSS 1/3/5 celulas; confiabilidade; confusao, accuracy, balanced accuracy e macro-F1"),
        ("Interpretacao", "erro menor e skill positivo contra baselines no MESMO catalogo; N/E=nao estimavel, nao zero; classes raras exigem suporte e incerteza"),
    ])


def print_metrics_panel(summary: dict, title="METRICAS MEDIDAS"):
    section(title)
    rows([(key, number(summary.get(key))) for key in ("crps", "rps", "mae_mm", "rmse_mm")]
         + [("celulas-lead validas", summary.get("n_valid", "N/E"))])
    print("Lead | CRPS     | MAE mm   | RMSE mm  | RPS      | Accuracy | Balanced | Macro F1 | Suporte")
    for lead, entry in summary.get("per_lead", {}).items():
        c = entry.get("classification", {})
        vals = [entry.get(k) for k in ("crps", "mae_mm", "rmse_mm", "rps")]
        vals += [c.get(k) for k in ("accuracy", "balanced_accuracy_observed_classes", "macro_f1_present_classes")]
        print(f"{lead:<4} | " + " | ".join(f"{number(v):>8}" for v in vals) + f" | {entry.get('n_valid', 'N/E')}")
        print("  suporte ponderado C0..C5: " + ", ".join(number(v) for v in c.get("support_weight", [])))
        print("  recall por classe C0..C5: " + ", ".join(number(v) for v in c.get("recall", [])))
        print("  precisao por classe C0..C5: " + ", ".join(number(v) for v in c.get("precision", [])))
        print("  F1 por classe C0..C5: " + ", ".join(number(v) for v in c.get("f1", [])))
        print("  confusao: linhas observadas, colunas previstas C0..C5; pesos, nao contagem inteira")
        for ci, matrix_row in enumerate(c.get("confusion_rows_observed_columns_predicted", [])):
            print(f"    C{ci}: " + " | ".join(number(v, 2) for v in matrix_row))
    print("Evento        | CSI     | ETS     | POD     | FAR     | Brier   | FSS3    | H / M / FA (ponderados)")
    for key, entry in summary.get("grid", {}).items():
        values = [entry.get(k) for k in ("csi", "ets", "pod", "far", "brier")]
        values.append(entry.get("fss", {}).get("3"))
        counts = "/".join(number(entry.get(k), 2) for k in ("hits", "misses", "false_alarms"))
        print(f"{key:<13} | " + " | ".join(f"{number(v):>7}" for v in values) + " | " + counts)
    print("Matriz de confusao completa e bins de confiabilidade: arquivo JSON do mesmo relatorio.")


def print_training_panel(cfg, *, checkpoint_dir, best_value, last_record,
                         data_ids, param_count, status="completed"):
    print_technical_panel(cfg, param_count)
    section("RESULTADO DESTA EXECUCAO | CONFIGURACAO NAO E RESULTADO")
    rows([("Estado", status), ("Ultima epoca", last_record.get("epoch", "nenhuma completa")),
          ("Dobra", last_record.get("fold", "ver checkpoint")),
          ("Treino/validacao", f"{last_record.get('training_samples','N/E')} / {last_record.get('validation_samples','N/E')} emissoes"),
          ("Diagnostico limitado", last_record.get("limited_run", "ver checkpoint")),
          ("Artefatos provisorios", last_record.get("provisional_artifacts", [])),
          ("Loss treino", number(last_record.get("train_loss"))),
          ("Loss validacao", number(last_record.get("val_loss"))),
          ("Melhor " + cfg.train.monitor_metric, number(best_value)),
          ("Ultimo LR", last_record.get("optimizer_lr", "N/E")),
          ("Pesos salvos", str(checkpoint_dir)),
          ("Teste cego", "NAO EXECUTADO por train.py. Execute evaluate.py somente depois de congelar o protocolo."),
          ("IDs dos artefatos", json.dumps(data_ids, ensure_ascii=False))])
    if last_record.get("validation_metrics"):
        print_metrics_panel(last_record["validation_metrics"], "VALIDACAO | ULTIMA EPOCA, NAO NECESSARIAMENTE A MELHOR")
    return {"status": status, "technical": technical_payload(cfg, param_count),
            "checkpoint_dir": str(checkpoint_dir), "best_value": best_value,
            "last_epoch": last_record, "data_ids": data_ids,
            "blind_test_status": "not_executed_by_train"}
