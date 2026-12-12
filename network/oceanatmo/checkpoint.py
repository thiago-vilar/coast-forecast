"""Checkpoints de retomada e pacote operacional — dois objetos distintos.

Checkpoints retomáveis são emitidos somente após uma época completa e validação,
com os gradientes já consumidos. Uma interrupção no meio da época repete aquela
época a partir do último checkpoint completo. Não há retomada mid-epoch ou
garantia de identidade bit a bit entre hardware/backend diferentes.
O pacote operacional carrega pesos EMA, normalização, calibração e identidades.

Gravação **sempre** em ``arquivo.tmp`` seguida de ``os.replace``. É a única
operação atômica disponível num filesystem compartilhado; sem ela, um job morto
no meio da escrita deixa um checkpoint truncado que só falha semanas depois.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import signal
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    """Remove o invólucro DDP sem alterar a API de checkpoint/EMA."""
    return model.module if hasattr(model, "module") else model


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def read_verified_checkpoint(path: Path) -> dict:
    """Verifica o manifesto antes de desserializar um checkpoint local confiável.

    SHA-256 detecta corrupção/trocas acidentais; não autentica a autoria. Nunca
    carregue arquivos pickle recebidos de uma fonte não confiável.
    """
    path = Path(path)
    manifest_path = path.with_suffix(".json")
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint não existe: {path}")
    if not manifest_path.is_file():
        raise RuntimeError(f"Manifesto SHA-256 ausente: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("file") != path.name or not manifest.get("sha256"):
        raise RuntimeError(f"Manifesto inválido para {path.name}")
    # O mesmo descritor é verificado e carregado, inclusive se outra escrita
    # atômica substituir o nome do arquivo durante a leitura.
    with path.open("rb") as fh:
        digest = hashlib.sha256()
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
        if digest.hexdigest() != manifest["sha256"]:
            raise RuntimeError(f"SHA-256 divergente: checkpoint corrompido {path}")
        fh.seek(0)
        return torch.load(fh, map_location="cpu", weights_only=False)


def _atomic_json_save(payload: dict, path: Path) -> None:
    from .reporting import json_safe
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(json_safe(payload), fh, indent=1, ensure_ascii=False, allow_nan=False)
        fh.flush()
        os.fsync(fh.fileno())
    tmp.replace(path)


def _atomic_copy(source: Path, destination: Path) -> None:
    tmp = destination.with_suffix(destination.suffix + ".tmp")
    with source.open("rb") as src, tmp.open("wb") as dst:
        shutil.copyfileobj(src, dst)
        dst.flush()
        os.fsync(dst.fileno())
    tmp.replace(destination)


def _atomic_torch_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as fh:
        torch.save(payload, fh)
        fh.flush()
        os.fsync(fh.fileno())
    tmp.replace(path)


def rng_state() -> dict:
    state = {"python": random.getstate(),
             "numpy": np.random.get_state(),
             "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


# --------------------------------------------------------------------------- EMA
class ExponentialMovingAverage:
    """Média móvel dos pesos. É a EMA que vai para produção, não o peso cru."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.9999):
        model = unwrap_model(model)
        self.decay = decay
        self.shadow = {k: v.detach().clone().float()
                       for k, v in model.state_dict().items()
                       if v.dtype.is_floating_point}

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        model = unwrap_model(model)
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k] = self.shadow[k].to(device=v.device, dtype=torch.float32)
                self.shadow[k].mul_(self.decay).add_(v.detach().float(), alpha=1 - self.decay)

    @torch.no_grad()
    def copy_to(self, model: torch.nn.Module) -> None:
        model = unwrap_model(model)
        sd = model.state_dict()
        for k, v in self.shadow.items():
            sd[k].copy_(v.to(device=sd[k].device, dtype=sd[k].dtype))

    def state_dict(self) -> dict:
        return {k: v.clone() for k, v in self.shadow.items()}

    def load_state_dict(self, state: dict) -> None:
        if state.keys() != self.shadow.keys():
            raise RuntimeError("EMA incompatível com os parâmetros do modelo")
        self.shadow = {k: v.detach().to(device=self.shadow[k].device,
                                      dtype=torch.float32).clone()
                       for k, v in state.items()}

    @contextmanager
    def average_parameters(self, model: torch.nn.Module):
        """Usa pesos EMA temporariamente e restaura os pesos de treino ao sair.

        A troca é feita parâmetro a parâmetro, sem manter uma segunda cópia
        completa do modelo além do próprio estado EMA.
        """
        model = unwrap_model(model)

        def swap() -> None:
            state = model.state_dict()
            for key, ema_value in list(self.shadow.items()):
                current = state[key].detach().clone().float()
                state[key].copy_(ema_value.to(device=state[key].device,
                                               dtype=state[key].dtype))
                self.shadow[key] = current

        swap()
        try:
            yield model
        finally:
            swap()


# --------------------------------------------------------------------------- gerente
@dataclass
class CheckpointManager:
    directory: Path
    keep_last: int = 3
    monitor: str = "val_crps"
    mode: str = "min"
    data_ids: dict = field(default_factory=dict)
    best_value: float = field(default=float("inf"))
    _rotation: list[Path] = field(default_factory=list)

    def __post_init__(self):
        if self.keep_last < 1:
            raise ValueError("keep_last deve ser >= 1")
        self.directory.mkdir(parents=True, exist_ok=True)
        if self.mode == "max":
            self.best_value = -float("inf")

    # ---------------------------------------------------------------- escrita
    def save(self, *, model, optimizer, scheduler, scaler, ema, epoch: int,
             global_step: int, metrics: dict, config_dict: dict,
             sampler_epoch: int, tag: str = "last", epoch_complete: bool = True,
             training_state: dict | None = None) -> Path:
        """Salva após optimizer/zero_grad; snapshots parciais nunca substituem last."""
        if Path(tag).name != tag or not tag:
            raise ValueError("tag deve ser um nome simples, sem diretórios")
        if tag == "last" and not epoch_complete:
            raise ValueError("last é reservado a épocas completas")
        if any(p.grad is not None for p in unwrap_model(model).parameters()):
            raise RuntimeError("Checkpoint requer limite seguro: optimizer.step e zero_grad")
        payload = {
            "format_version": 2,
            "resume_policy": "epoch_boundary",
            "epoch_complete": bool(epoch_complete),
            "training_state": dict(training_state or {}),
            "model_state_dict": unwrap_model(model).state_dict(),
            "ema_state_dict": ema.state_dict() if ema is not None else None,
            "ema_decay": ema.decay if ema is not None else None,
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
            "scaler_state_dict": scaler.state_dict() if scaler else None,
            "epoch": epoch,
            "global_step": global_step,
            "sampler_epoch": sampler_epoch,
            "metrics": metrics,
            "best_value": self.best_value,
            "rng": rng_state(),
            "config": config_dict,
            "data_ids": self.data_ids,
            "git_commit": _git_commit(),
            "torch_version": torch.__version__,
        }
        path = self.directory / f"{tag}.pt"
        # Guarda a nova época antes de trocar last: uma interrupção entre o .pt
        # e o manifesto não destrói a última geração verificável.
        archive = (self.directory / f"epoch_{epoch:06d}_step_{global_step:012d}.pt"
                   if tag == "last" else path)
        _atomic_torch_save(payload, archive)
        manifest = {"file": archive.name, "sha256": sha256_file(archive),
                    "epoch": epoch, "global_step": global_step,
                    "epoch_complete": bool(epoch_complete),
                    "metrics": metrics, "data_ids": self.data_ids}
        _atomic_json_save(manifest, archive.with_suffix(".json"))
        if tag == "last":
            _atomic_copy(archive, path)
            _atomic_json_save({**manifest, "file": path.name}, path.with_suffix(".json"))
        if tag == "last" or tag.startswith("step_"):
            self.rotate(archive)
        return path

    def rotate(self, path: Path) -> None:
        """Retém K épocas e K snapshots de passos, inclusive após reiniciar o job."""
        pattern = "epoch_*_step_*.pt" if path.name.startswith("epoch_") else "step_*.pt"
        self._rotation = sorted(self.directory.glob(pattern))
        for old in self._rotation[:-self.keep_last]:
            for p in (old, old.with_suffix(".json")):
                p.unlink(missing_ok=True)
        self._rotation = self._rotation[-self.keep_last:]

    def is_better(self, value: float) -> bool:
        return value < self.best_value if self.mode == "min" else value > self.best_value

    def maybe_save_best(self, value: float, **kwargs) -> bool:
        if not np.isfinite(value) or not self.is_better(value):
            return False
        self.best_value = value
        self.save(tag=f"best_{self.monitor}", **kwargs)
        return True

    # ---------------------------------------------------------------- leitura
    def load(self, path: Path, *, model, optimizer=None, scheduler=None,
             scaler=None, ema=None, strict: bool = True) -> dict:
        payload = read_verified_checkpoint(path)
        if optimizer is not None and (payload.get("format_version") != 2
                                      or not payload.get("epoch_complete")):
            raise RuntimeError(
                "Retomada requer checkpoint v2 de época completa. Use last.pt ou "
                "epoch_*.pt; snapshots step_* e checkpoints antigos servem apenas "
                "para diagnóstico/inferência. A primeira época incompleta não tem last.")
        if optimizer is not None and "epochs_without_improvement" not in payload.get("training_state", {}):
            raise RuntimeError("Checkpoint não contém estado de early stopping para retomar")
        stored = payload.get("data_ids", {})
        if self.data_ids and stored != self.data_ids:
            raise RuntimeError(
                "identidades de dados divergem entre o checkpoint e os artefatos em disco.\n"
                f"checkpoint: {stored}\nartefatos : {self.data_ids}\n"
                "Rodar um modelo sobre máscara diferente da de treino é o modo de falha "
                "mais provável em operação. Regenere os artefatos ou use outro checkpoint."
            )
        unwrap_model(model).load_state_dict(payload["model_state_dict"], strict=strict)
        if optimizer and payload.get("optimizer_state_dict"):
            optimizer.load_state_dict(payload["optimizer_state_dict"])
        if scheduler and payload.get("scheduler_state_dict"):
            scheduler.load_state_dict(payload["scheduler_state_dict"])
        if scaler and payload.get("scaler_state_dict"):
            scaler.load_state_dict(payload["scaler_state_dict"])
        if ema and payload.get("ema_state_dict"):
            ema.load_state_dict(payload["ema_state_dict"])
            if payload.get("ema_decay") is not None:
                ema.decay = float(payload["ema_decay"])
        if optimizer is not None and payload.get("rng"):
            restore_rng(payload["rng"])
        self.best_value = payload.get("best_value", self.best_value)
        return payload


def export_operational(path: Path, *, ema, config_dict: dict, normalizer_meta: dict,
                       calibration: dict | None, data_ids: dict) -> Path:
    """Peso de inferência verificado; arquivos de stats/mascaras continuam necessários.

    Calibração ainda não é aplicada por predict.py: recusa não-None para não
    silenciosamente descartar um calibrador fornecido pelo operador.
    """
    if calibration is not None:
        raise NotImplementedError("calibração operacional não implementada; não exportar como aplicada")
    payload = {"format_version": 2, "epoch_complete": False,
               "model_state_dict": ema.state_dict(), "ema_state_dict": ema.state_dict(),
               "ema_decay": ema.decay, "config": config_dict,
               "normalizer": normalizer_meta, "calibration": calibration,
               "data_ids": data_ids, "kind": "operational"}
    _atomic_torch_save(payload, path)
    manifest = {"file": path.name, "sha256": sha256_file(path), "data_ids": data_ids}
    _atomic_json_save(manifest, path.with_suffix(".json"))
    return path


def _git_commit() -> str | None:
    try:
        import subprocess
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                             text=True, timeout=5, cwd=Path(__file__).resolve().parent)
        return out.stdout.strip() or None
    except Exception:
        return None


# --------------------------------------------------------------------------- preempção
class PreemptionGuard:
    """Apenas sinaliza saída. O loop grava no próximo limite do otimizador.

    Não faz I/O nem lê tensores dentro do handler. O scheduler precisa entregar
    o sinal ao processo Python (um sinal apenas para o shell batch não basta).
    """

    def __init__(self):
        self.triggered = False
        self.signal_number = None
        self._previous = {}
        for sig in (getattr(signal, "SIGUSR1", None), signal.SIGTERM):
            if sig is not None:
                try:
                    self._previous[sig] = signal.signal(sig, self._handle)
                except (ValueError, OSError):
                    pass                                  # threads/Windows: sem sinal

    def _handle(self, signum, frame):
        if self.triggered:
            return
        self.triggered = True
        self.signal_number = signum

    def close(self) -> None:
        for sig, previous in self._previous.items():
            signal.signal(sig, previous)
        self._previous.clear()
