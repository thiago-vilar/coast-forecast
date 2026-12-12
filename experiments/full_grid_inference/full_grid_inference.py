"""Inferência em grade completa com o checkpoint EMA do experimento 06 (sem treino): condição A (rede original).
Grava, por emissão, a média prevista (mm) e as probabilidades de excedência em TODAS as células do recorte 41x25, nos 9
horizontes, para 9 limiares (inclui os níveis diários do INMET: 50 e 100 mm). Retoma de onde parou.
Uso: python full_grid_inference.py --anos 2022 2025 --out $CF_FULLGRID/teste   (e --anos 2015 2021 --out $CF_FULLGRID/historico)

Nota de rastreabilidade: a rodada arquivada (cluster, 2026) calculou, além de A, seis condições exploratórias de
neutralização/troca da TSM que o artigo não usa. Cada condição era uma passada própria da rede, de modo que a condição A
gravada é idêntica à desta versão, que só a calcula; o arquivo .npz traz p com forma [1, ...] em vez de [7, ...].
"""
import argparse, os, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import LIMIARES, prob   # noqa: E402

NOMES = ["A"]

def main(a):
    import torch
    from common import KEYS, tensor, prepare, write_json, APP, DADOS, ARQUIVADA
    os.environ.update(OAF_RUNS_ROOT=str(APP / "runs"), OAF_ARTIFACTS_ROOT=str(APP / "artifacts"))
    t0 = time.monotonic()
    cfg, val, make, model, ckpt = prepare(APP, DADOS)
    del val
    ds = make(a.anos[0], a.anos[1])
    datas = [str(ds.axis.date(i)) for i in ds.catalog.issues]
    pasta = a.out / "datas"; pasta.mkdir(parents=True, exist_ok=True)
    write_json(a.out / "plano.json", dict(anos=a.anos, emissoes=len(datas), limiares=LIMIARES, condicoes=NOMES,
                                          checkpoint=str(ckpt), primeira=datas[0], ultima=datas[-1]))
    blocos = [np.arange(k, min(k + 30, len(datas))) for k in range(0, len(datas), 30)]
    ordem = np.concatenate([blocos[i] for i in np.random.default_rng(606).permutation(len(blocos))])
    feitos, tempos = 0, []
    for k in ordem:
        dest = pasta / (datas[k] + ".npz")
        if dest.exists():
            feitos += 1; continue
        if time.monotonic() - t0 + max(tempos[-8:] or [0]) + 120 > a.horas * 3600:
            break
        t = time.monotonic()
        item = ds[k]
        base = {key: tensor(item[key]) for key in KEYS}
        res = [prob(model, cfg, base)]
        P = np.stack([r[0] for r in res]).astype(np.float32)      # [1, 9 leads, 9 limiares, 41, 25]
        M = np.stack([r[1] for r in res]).astype(np.float16)      # [1, 9 leads, 41, 25] média prevista (mm)
        controle = np.nan
        arq = ARQUIVADA / (datas[k] + ".npz")
        if arq.exists():                                      # confere A contra a rodada arquivada (1,10,20,50,100 mm)
            with np.load(arq, allow_pickle=False) as z:
                r, c = np.nonzero(item["rmr_weights"] > 0)
                sel = [LIMIARES.index(x) for x in (1, 10, 20, 50, 100)]
                controle = float(abs(res[0][0][:, sel][:, :, r, c] - z["exceedance"][0]).max())
            if controle > 1e-3:
                raise RuntimeError(f"{datas[k]}: controle divergiu ({controle})")
        tmp = dest.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, p=P, media_mm=M, obs=item["y_rain_mm"].astype(np.float32), valido=item["target_valid"].astype(bool),
                            peso_regional=item["regional_weights"].astype(np.float32), peso_rmr=item["rmr_weights"].astype(np.float32),
                            condicoes=np.array(NOMES), limiares=np.array(LIMIARES), controle=controle)
        tmp.replace(dest)
        tempos.append(time.monotonic() - t); feitos += 1
        if feitos == 1 or feitos % 25 == 0:
            print(f"{feitos}/{len(datas)} emissões; {tempos[-1]:.1f} s; controle {controle:.2e}", flush=True)
        del base, res, item
        torch.cuda.empty_cache()
    write_json(a.out / "status.json", dict(emissoes=feitos, total=len(datas), completo=feitos == len(datas),
                                           horas=(time.monotonic() - t0) / 3600))
    print(f"Fim: {feitos}/{len(datas)} emissões", flush=True)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--anos", nargs=2, type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--horas", type=float, default=22.5)
    main(p.parse_args())
