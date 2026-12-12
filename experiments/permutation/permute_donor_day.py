"""PERMUTA06 — que parcela da previsão de chuva da RMR se sustenta no oceano e que parcela na atmosfera.

Rede do experimento 06, pesos congelados (EMA), sem treino. Para cada emissão de 2015–2025, os campos de
um grupo de entradas são trocados pelos de um DIA DOADOR real: mesma época do ano (±15 dias) e OUTRO ano. A entrada
continua realista, mas perde a ligação com a chuva daquele dia (importância por permutação, Breiman 2001).

Grupos (os mesmos para as duas trocas, tratamento simétrico):
  OCEANO     sst, slhf e sshf sobre o mar (fração de terra < 0,5), ramos rápido e lento + os 5 campos ORAS5
             (x_ocean e suas máscaras/idades), todos do doador;
  ATMOSFERA  os outros 22 canais ERA5 em todo o domínio + slhf e sshf sobre a terra, ramos rápido e lento, do doador;
  FIXOS      relevo, máscaras e calendário: nunca trocados.
Condições por emissão (1 doador sorteado com semente fixa): A | O | T | OT  (O = oceano trocado; T = atmosfera trocada; OT = ambos).
A condição A é lida da inferência em grade completa (../full_grid_inference, mesmos pesos, já calculada); só O, T e OT passam pela rede: 3 passagens por emissão.
Ordem: primeiro as 1315 emissões do teste cego (2022–2025), embaralhadas; depois 2015–2021, embaralhadas. Qualquer
parada deixa uma amostra aleatória utilizável.
A divisão de Shapley (2 grupos) é calculada fora do cluster a partir destas 7 probabilidades.
Grava por emissão, só nas 9 células da RMR: p [7, 9 horizontes, 9 limiares, célula], chuva observada, validade, pesos,
datas doadoras e o estado do oceano costeiro (0–20°S, 40–30°O, só mar) no dia anterior à emissão, para a PERMANOVA.
Verificações: condição A contra a inferência em grade completa (controle_A); na primeira emissão, troca com o próprio dia = A (diferença 0).
Retoma de onde parou. --teste N roda só N emissões e para.
"""
import argparse, os, sys, time
from pathlib import Path
import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent))
from common import APP, DADOS, LIMIARES, doy366, gravar_json, prob, controle_A

VERSAO = "permuta06-v1"
OCEANO_ERA5 = ("sst", "slhf", "sshf")
OCEANO_KEYS = ("x_ocean", "ocean_time_valid", "ocean_input_mask", "ocean_age_days")
COND = ["A", "O_d1", "T_d1", "OT_d1"]
JANELA = 15


def doadores(datas, rng_seed):
    """Para cada data, 2 doadores: mesma época (±15 dias, calendário circular) e anos diferentes entre si e da data."""
    d = np.array(datas, "datetime64[D]"); ano = d.astype("datetime64[Y]").astype(int) + 1970; dd = doy366(d)
    out = {}
    for i, x in enumerate(datas):
        dist = np.minimum(abs(dd - dd[i]), 366 - abs(dd - dd[i]))
        cand = np.flatnonzero((dist <= JANELA) & (ano != ano[i]))
        rng = np.random.default_rng(rng_seed + int(d[i].astype(int)))
        rng.shuffle(cand)
        esc, anos = [], set()
        for k in cand:
            if ano[k] not in anos:
                esc.append(datas[k]); anos.add(ano[k])
            if len(esc) == 2: break
        out[x] = esc[:1]
    return out


def trocar(item, doador, grupo, mar, idx_oc, n_canais):
    """Copia o item e troca o grupo ('O', 'T' ou 'OT') pelos campos do doador. Devolve dicionário de arrays."""
    xf, xs = np.array(item["x_fast"], copy=True), np.array(item["x_slow"], copy=True)
    df, dsl = np.asarray(doador["x_fast"]), np.asarray(doador["x_slow"])
    out = {}
    oc = np.zeros(n_canais, bool); oc[idx_oc] = True
    if "O" in grupo:
        for i in idx_oc:
            xf[:, i][:, mar] = df[:, i][:, mar]; xs[:, i][:, mar] = dsl[:, i][:, mar]
        for k in OCEANO_KEYS:
            out[k] = np.asarray(doador[k])
    if "T" in grupo:
        xf[:, ~oc] = df[:, ~oc]; xs[:, ~oc] = dsl[:, ~oc]
        for i in idx_oc[1:]:                     # slhf e sshf sobre a terra pertencem à atmosfera
            xf[:, i][:, ~mar] = df[:, i][:, ~mar]; xs[:, i][:, ~mar] = dsl[:, i][:, ~mar]
    out["x_fast"], out["x_slow"] = xf, xs
    return out


def ler_A(data):
    """Probabilidades da rede original já calculadas na inferência em grade completa, ou None."""
    from common import SIMETRIA
    for sub in ("teste", "historico"):
        f = SIMETRIA / sub / "datas" / (data + ".npz")
        if f.exists():
            with np.load(f, allow_pickle=False) as z:
                return z["p"][0]
    return None


def costa(bbox, mar):
    n, s, w, e = bbox; H, W = mar.shape
    lat = np.repeat(np.linspace(n, s, H)[:, None], W, 1); lon = np.repeat(np.linspace(w, e, W)[None], H, 0)
    return mar & (lat <= 0) & (lat > -20) & (lon >= -40) & (lon < -30)


def main(a):
    import torch
    from common import KEYS, tensor, prepare
    os.environ.update(OAF_RUNS_ROOT=str(APP / "runs"), OAF_ARTIFACTS_ROOT=str(APP / "artifacts"))
    t0 = time.monotonic()
    cfg, val, make, model, ckpt = prepare(APP, DADOS)
    del val
    from config import ATMO_CHANNELS
    if a.fracao_gpu < 1:
        torch.cuda.set_per_process_memory_fraction(a.fracao_gpu)
    ds = make(2015, 2025)
    indice = {str(ds.axis.date(i)): k for k, i in enumerate(ds.catalog.issues)}
    mar = ds.masks.context_land_fraction < 0.5
    mc = costa(cfg.domain.context_bbox, mar)
    idx_oc = [ATMO_CHANNELS.index(c) for c in OCEANO_ERA5]
    todas = sorted(indice); DOA = doadores(todas, 606)
    rng = np.random.default_rng(1010); te = [d for d in todas if d >= "2022-03-15"]; ou = [d for d in todas if d < "2022-03-15"]
    rng.shuffle(te); rng.shuffle(ou); datas = te + ou
    minhas = datas[a.parte::a.partes]
    if a.teste: minhas = minhas[:a.teste]
    a.out.mkdir(parents=True, exist_ok=True); pasta = a.out / "emissoes"; pasta.mkdir(exist_ok=True)
    if a.parte == 0:
        gravar_json(a.out / "plano.json", dict(versao=VERSAO, condicoes=COND, limiares=list(LIMIARES), oceano_era5=list(OCEANO_ERA5),
                    oceano_oras5="x_ocean (5 campos, 12 meses)", janela_doador_dias=JANELA, semente_doadores=606, n_datas=len(todas),
                    celulas_mar=int(mar.sum()), celulas_costa=int(mc.sum()), canais_atmosfera=[c for c in ATMO_CHANNELS if c not in OCEANO_ERA5],
                    partes=a.partes, checkpoint=str(ckpt)))
    nf = cfg.data.history_days
    feitos, tempos, auto = 0, [], False
    for data in minhas:
        destino = pasta / (data + ".npz")
        if destino.exists():
            feitos += 1; continue
        if time.monotonic() - t0 + max(tempos[-5:] or [0]) + 120 > a.horas * 3600:
            break
        if len(DOA[data]) < 1:
            print(f"sem doador para {data}; pulada", flush=True); continue
        t = time.monotonic()
        item = ds[indice[data]]; base = {k: tensor(item[k]) for k in KEYS}
        wr = np.asarray(item["rmr_weights"]).astype(np.float32); r, c_ = np.nonzero(wr > 0)
        obs = np.asarray(item["y_rain_mm"])[:, r, c_].astype(np.float32)
        valid = np.asarray(item["target_valid"]).astype(bool)[:, r, c_]
        P = np.zeros((len(COND), 9, len(LIMIARES), len(r)), np.float32)
        pA = ler_A(data)
        if pA is None or feitos < 3:                # sem arquivo da grade completa, ou nas 3 primeiras: calcula e confere
            pA = prob(model, cfg, base)[0]; controle, _ = controle_A(data, pA, item["rmr_weights"])
        else:
            controle = 0.0
        P[0] = pA[:, :, r, c_]
        if not auto:                              # verificação: trocar pelo próprio dia não muda nada
            b = dict(base, **{k: tensor(v) for k, v in trocar(item, item, "OT", mar, idx_oc, len(ATMO_CHANNELS)).items()})
            dif = float(abs(prob(model, cfg, b)[0] - pA).max())
            if dif > 1e-5: raise SystemExit(f"FALHA: troca pelo próprio dia mudou a previsão ({dif:.2e})")
            print(f"verificação auto-troca OK ({dif:.1e})", flush=True); auto = True
        j = 1
        for doa in DOA[data]:
            itd = ds[indice[doa]]
            for g in ("O", "T", "OT"):
                b = dict(base, **{k: tensor(v) for k, v in trocar(item, itd, g, mar, idx_oc, len(ATMO_CHANNELS)).items()})
                P[j] = prob(model, cfg, b)[0][:, :, r, c_]; j += 1
            del itd
        # estado do oceano costeiro no dia anterior à emissão (unidades físicas) para a PERMANOVA
        g0 = ds.axis.index(np.datetime64(data))
        oc_era5 = [np.nanmean(np.asarray(ds.axis.read_range(c, g0 - 3, g0, ds.ctx_y, ds.ctx_x))[:, mc]) for c in OCEANO_ERA5]
        oras, _, _ = ds._read_ocean(np.datetime64(data)); oras = np.asarray(oras)
        oc_oras = [np.nanmean(oras[-1, k][mc]) for k in range(oras.shape[1])]
        tmp = destino.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, p=P, obs=obs, val=valid, w=wr[r, c_], rc=np.stack([r, c_]), controle=controle,
                            doadores=np.array(DOA[data]), costa=np.array(oc_era5 + oc_oras, np.float32))
        tmp.replace(destino)
        tempos.append(time.monotonic() - t); feitos += 1
        if feitos == 1 or feitos % 25 == 0:
            resta = (len(minhas) - feitos) * np.mean(tempos[-25:]) / 3600
            print(f"parte {a.parte}: {feitos}/{len(minhas)} {data}; {tempos[-1]:.1f} s; faltam ~{resta:.1f} h; controle {controle:.1e}", flush=True)
        del base, item
        torch.cuda.empty_cache()
    gravar_json(a.out / f"status_{a.parte}.json", dict(versao=VERSAO, parte=a.parte, emissoes=feitos, total=len(minhas),
                                                       completo=feitos == len(minhas), teste=a.teste, horas=(time.monotonic() - t0) / 3600))
    print(f"parte {a.parte} fim: {feitos}/{len(minhas)} emissões", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--parte", type=int, default=0)
    p.add_argument("--partes", type=int, default=1)
    p.add_argument("--horas", type=float, default=20)
    p.add_argument("--fracao_gpu", type=float, default=1.0)
    p.add_argument("--teste", type=int, default=0)
    main(p.parse_args())
