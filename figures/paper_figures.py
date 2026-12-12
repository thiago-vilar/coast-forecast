"""Figuras do artigo IEEE Access v11, em português (pt) e inglês (en).
Norma da revista: Arial 8–9 pt no tamanho final; rótulos (a), (b)... em Times New Roman 8 pt centrados abaixo de cada painel;
eixos com nome por extenso e unidade entre parênteses; PNG 600 dpi; largura de coluna (85 mm) ou de página (177 mm).
Uso: import figuras_v11 as F; F.todas("pt", pasta); F.todas("en", pasta)"""
import os
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Rectangle, FancyArrowPatch, Polygon, Ellipse, FancyBboxPatch
from matplotlib.colors import to_rgb, LinearSegmentedColormap

for f in Path(os.environ.get("CF_FONTS", Path.home() / ".fonts")).glob("*.ttf"):
    fm.fontManager.addfont(str(f))
MM = 1 / 25.4
RAIZ = Path(__file__).resolve().parents[1]
R = Path(os.environ.get("CF_RESULTS", RAIZ / "results"))
OCE, OCE2, OCE3, ATM, ATM2, INK, MUT, GRID, SAND = "#0b6a8f", "#3d9dbf", "#a8d8e6", "#e0892b", "#f4c58a", "#1b1f24", "#5b6470", "#e6e9ed", "#efe9da"
NEU = "#b9c0ca"
LANG = ["pt"]


def L(pt, en):
    return pt if LANG[0] == "pt" else en


def N(x, nd=0):
    s = f"{x:.{nd}f}"
    return s.replace(".", ",") if LANG[0] == "pt" else s


def estilo():
    plt.rcdefaults()
    plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "legend.fontsize": 8, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                         "axes.edgecolor": MUT, "xtick.color": MUT, "ytick.color": MUT, "xtick.labelcolor": INK, "ytick.labelcolor": INK, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                         "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 5, "grid.color": GRID, "grid.linewidth": 0.6,
                         "axes.axisbelow": True, "savefig.dpi": 600})


def rotulos(fig, axs, gap_pt=3):
    fig.canvas.draw(); rend = fig.canvas.get_renderer()
    for ax, Lt in zip(axs, "abcdefgh"):
        bb = ax.get_tightbbox(rend); we = ax.get_window_extent(rend)
        fig.text(*fig.transFigure.inverted().transform(((we.x0 + we.x1) / 2, bb.y0 - gap_pt * fig.dpi / 72)), f"({Lt})",
                 ha="center", va="top", fontname="Times New Roman", fontsize=8)


def salvar(fig, destino):
    fig.savefig(destino, bbox_inches="tight", pad_inches=0.02); plt.close(fig)


def tint(c, f):
    c = np.array(to_rgb(c)); return tuple(c + (1 - c) * f) if f > 0 else tuple(c * (1 + f))


# ================================================================ Fig. 1: o oceano na previsão (página)
def principal(destino):
    estilo()
    lsm = np.load(RAIZ / "network/artifacts/invariants/lsm.npy").astype(float)
    LAT = 30 - 0.25 * np.arange(lsm.shape[0]); LON = -100 + 0.25 * np.arange(lsm.shape[1])
    fig = plt.figure(figsize=(134 * MM, 52 * MM))
    a = fig.add_axes([0.0, 0.10, 0.33, 0.82]); b = fig.add_axes([0.465, 0.17, 0.215, 0.72]); c = fig.add_axes([0.865, 0.17, 0.135, 0.72])
    xx, yy = np.meshgrid(LON, LAT)
    fundo = np.where(lsm < 0.5, -np.hypot((xx + 35) / 1.6, yy + 8), np.nan)
    a.pcolormesh(LON, LAT, fundo, cmap=LinearSegmentedColormap.from_list("mar", ["#8fc3df", "#c9e3f1", "#eef6fb"]), vmin=-32, vmax=0, shading="auto", rasterized=True)
    a.contourf(LON, LAT, lsm, levels=[0.5, 1.1], colors=[SAND]); a.contour(LON, LAT, lsm, levels=[0.5], colors=[MUT], linewidths=0.4)
    for (n, s, w, e), cor in (((-5, -12, -30, -20), OCE), ((-6, -10, -34, -30), OCE2)):
        a.add_patch(Rectangle((w, s), e - w, n - s, fc=cor, alpha=0.22, ec=cor, lw=1.1, zorder=4))
    rot = dict(zorder=6, fontweight="bold", bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.6))
    a.text(-25, -4.4, L("2–3 dias", "2–3 days"), ha="center", va="bottom", color=tint(OCE, -0.25), **rot)
    a.text(-36.0, -1.6, L("1 dia", "1 day"), ha="center", va="bottom", color=tint(OCE2, -0.25), **rot)
    a.plot([-35.2, -32.6], [-1.5, -5.8], color=tint(OCE2, -0.25), lw=0.7, zorder=6)
    for p0, p1, lw in (((-13, -14.5), (-31.5, -6.6), 1.1), ((-14, -17.5), (-33.6, -9.0), 1.7), ((-17, -19.5), (-34.4, -11.4), 1.1)):
        a.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=9, color=ATM, lw=lw, connectionstyle="arc3,rad=-0.14", zorder=5))
    a.text(-22.0, -22.6, L("alísios de sudeste", "southeast trades"), color=tint(ATM, -0.3), ha="center", va="center", fontweight="bold",
           bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.6), zorder=6)
    a.plot(-35.0, -8.05, marker="*", ms=11, color="#ffd24a", mec=INK, mew=0.6, zorder=7)
    a.text(-36.4, -8.6, "Recife", ha="right", va="center", fontweight="bold", zorder=7)
    a.set_xlim(-50, -8); a.set_ylim(-24.5, 4.5); a.set_aspect("equal")
    oe = L("O", "W")
    a.set_xticks([-50, -40, -30, -20, -10], [f"50°{oe}", f"40°{oe}", f"30°{oe}", f"20°{oe}", f"10°{oe}"]); a.set_yticks([-20, -10, 0], ["20°S", "10°S", "0°"])
    for s_ in ("top", "right"): a.spines[s_].set_visible(True)
    a.set_xlabel("Longitude"); a.set_ylabel("Latitude"); a.set_title(L("Do oceano à costa", "From ocean to coast"))
    Cc = pd.read_csv(R / "composicao_chuva_forte.csv")
    for v, cor, lab in (("tcwv|oceano_1d", ATM, L("vapor d’água", "water vapor")), ("sst|oceano_1d", OCE, L("temperatura do mar", "sea temperature")),
                        ("evap|oceano_1d", OCE2, L("evaporação", "evaporation"))):
        d = Cc[Cc.variavel == v].sort_values("defasagem")
        b.fill_between(d.defasagem, d.IC025, d.IC975, color=cor, alpha=0.2, lw=0)
        b.plot(d.defasagem, d.media_padronizada, color=cor, lw=1.5, marker="o", ms=2.4, label=lab)
    b.legend(loc="upper left", handlelength=1.3, borderaxespad=0.1, labelspacing=0.2)
    b.axhline(0, color=MUT, lw=0.5); b.set_xlim(-7.3, 0.25); b.set_xticks([-7, -5, -3, -1, 0], ["−7", "−5", "−3", "−1", "0"])
    b.set_yticks([-0.5, 0, 0.5, 1, 1.5, 2, 2.5], ["−" + N(0.5, 1), "0", N(0.5, 1), "1", N(1.5, 1), "2", N(2.5, 1)]); b.set_ylim(-0.75, 2.95); b.grid(axis="y")
    b.set_xlabel(L("Dias antes da chuva forte (dias)", "Days before heavy rain (days)"))
    b.set_ylabel(L("Desvio do normal do mês\n(desvios-padrão)", "Departure from monthly\nnormal (standard deviations)"))
    b.set_title(L("O mar avisa dias antes", "The sea signals days ahead"))
    p = pd.read_csv(R / "parcela_oceano.csv"); p["lead"] = p["lead"].astype(str)
    rows = [(f"{k}", p[(p.faixa == "todas") & (p.lead == str(k))].iloc[0], OCE) for k in range(4)]
    rows.append(("1\n(20–50 mm)", p[(p.faixa == "20–50") & (p.lead == "1")].iloc[0], ATM))
    Lr = np.arange(len(rows)) + np.array([0, 0, 0, 0, 0.45])
    for y, (lab, r, cor) in zip(Lr, rows):
        c.barh(y, r.parcela, color=cor, height=0.62)
        c.plot([r.IC025, r.IC975], [y, y], color=INK, lw=0.8)
        c.text(r.IC975 + 1.2, y, f"{r.parcela:.0f}%", va="center", fontweight="bold", color=tint(cor, -0.2))
    c.set_yticks(Lr, [r[0] for r in rows]); c.invert_yaxis(); c.set_xlim(0, 46); c.set_xticks([0, 20, 40])
    c.set_xlabel(L("Parcela do acerto vinda\ndo oceano (%)", "Share of skill coming\nfrom the ocean (%)")); c.set_ylabel(L("Antecedência (dias)", "Lead time (days)"))
    c.set_title(L("A parcela do oceano", "The ocean’s share"))
    rotulos(fig, [a, b, c]); salvar(fig, destino)


# ================================================================ Fig. 2: arquitetura (página)
def arquitetura(destino):
    plt.rcdefaults(); plt.rcParams.update({"font.family": "Arial", "savefig.dpi": 600})
    DX, DY = 0.55, 0.42
    AZ, AZ2, VI, TE, ROX, LAR, AMA, ROS = "#2b7bd6", "#5aa9f0", "#7b5cd6", "#0f9a8a", "#8e44ad", "#f2784b", "#f6b93b", "#e84393"

    def cubo(ax, x, y, w, h, d, cor, z=3):
        ec = tint(cor, -0.45)
        fr = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
        tp = [(x, y + h), (x + w, y + h), (x + w + d * DX, y + h + d * DY), (x + d * DX, y + h + d * DY)]
        sd = [(x + w, y), (x + w + d * DX, y + d * DY), (x + w + d * DX, y + h + d * DY), (x + w, y + h)]
        for pts, f in ((sd, -0.25), (tp, 0.35), (fr, 0.0)):
            ax.add_patch(Polygon(pts, closed=True, fc=tint(cor, f), ec=ec, lw=0.6, zorder=z, joinstyle="round"))
        return (x + w + d * DX, y + h / 2 + d * DY / 2)

    def pilha(ax, x, y, w, h, n, passo, cores, z=3):
        for k in range(n):
            xx, yy = x + k * passo * DX, y + k * passo * DY
            ax.add_patch(Polygon([(xx, yy), (xx + w, yy), (xx + w, yy + h), (xx, yy + h)], fc=cores[k % len(cores)], ec="white", lw=0.8, zorder=z + k))
        return x + (n - 1) * passo * DX + w, y + (n - 1) * passo * DY + h / 2

    def seta(ax, a, b, cor="#555555", rad=0.0, lw=1.3, z=2):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9, color=cor, lw=lw, connectionstyle=f"arc3,rad={rad}", zorder=z))

    fig, ax = plt.subplots(figsize=(177 * MM, 3.55)); ax.set_xlim(0, 100); ax.set_ylim(-2, 49); ax.axis("off")

    def T(x, y, s, fs=8, ha="center", **k):
        ax.text(x, y, s, ha=ha, va="center", fontsize=fs, zorder=30, **k)
    TIT = dict(fs=9, fontweight="bold"); CZ = "#333333"
    linhas = [(33.0, AZ, L("Atmosfera recente", "Recent atmosphere"), L("ERA5, 16 dias", "ERA5, 16 days")),
              (18.0, VI, L("Atmosfera lenta", "Slow atmosphere"), L("ERA5, dias −64 a −17", "ERA5, days −64 to −17")),
              (3.6, TE, L("Oceano", "Ocean"), L("ORAS5, 12 meses", "ORAS5, 12 months"))]
    fim = []
    for y, c, tit, sub in linhas:
        fim.append(pilha(ax, 1.5, y, 9.5, 5.4, 6, 1.25, [tint(c, f) for f in (0.6, 0.45, 0.3, 0.18, 0.08, 0.0)]))
        T(7.6, y + 9.6, tit, color=tint(c, -0.35), **TIT); T(1.5, y - 1.9, sub, color=CZ, ha="left")
    enc = [(20, 26.5, 2.0, 12.0, 9.0, "64"), (25, 28.0, 2.6, 9.4, 7.0, "128"), (30.6, 29.4, 3.2, 7.0, 5.2, "192"), (36.6, 30.6, 3.8, 5.0, 3.8, "256"), (43.0, 31.6, 4.4, 3.4, 2.6, "384")]
    grad = [tint(AZ2, 0.25), AZ2, AZ, tint(AZ, -0.15), tint(AZ, -0.3)]; sai = []
    for (x, y, w, h, d, l2), c in zip(enc, grad):
        sai.append(cubo(ax, x, y, w, h, d, c, z=5)); T(x + w / 2, 24.6, l2, color=CZ)
    T(35.0, 46.0, L("Codificador U-Net", "U-Net encoder"), color=tint(AZ, -0.3), **TIT); T(35.0, 43.5, L("memória ConvLSTM", "ConvLSTM memory"), color=CZ)
    seta(ax, (fim[0][0] + 0.6, fim[0][1]), (19.6, 32.5))
    cubo(ax, 24, 17.2, 6.0, 3.6, 2.8, VI, z=5); T(33.0, 16.0, L("ConvLSTM\nlento", "slow\nConvLSTM"), color=CZ, ha="left", linespacing=1.0)
    seta(ax, (fim[1][0] + 0.6, fim[1][1]), (23.6, 19.0)); seta(ax, (32.6, 19.4), (45.6, 31.2), cor=VI, rad=0.3, lw=1.5)
    for (x, y, w, h, d), c in zip([(22, 4.2, 2.2, 7.5, 5.0), (26.4, 5.0, 2.8, 5.8, 3.8), (31.4, 5.8, 3.4, 4.2, 2.8)], [tint(TE, 0.3), TE, tint(TE, -0.2)]):
        cubo(ax, x, y, w, h, d, c, z=5)
    T(33.0, 1.2, L("convolução com máscara\ne atenção temporal", "masked convolution\nand temporal attention"), color=CZ, linespacing=1.0)
    seta(ax, (fim[2][0] + 0.6, fim[2][1]), (21.6, 7.8))
    for r, al in ((7.5, 0.10), (5.8, 0.16), (4.3, 0.24)):
        ax.add_patch(Ellipse((55.6, 24.2), 2 * r + 6, 2 * r + 9, fc=ROS, alpha=al, lw=0, zorder=1))
    cubo(ax, 51.5, 19.0, 6.0, 9.0, 5.0, ROX, z=6)
    T(58.0, 44.6, L("Acoplamento\noceano–atmosfera", "Ocean–atmosphere\ncoupling"), color=tint(ROX, -0.2), linespacing=1.05, **TIT)
    T(58.0, 39.6, L("modulação, atenção\ncruzada e grafo", "modulation, cross-\nattention and graph"), color=CZ, linespacing=1.05)
    seta(ax, sai[-1], (51.3, 25.5), cor=AZ, lw=1.5)
    seta(ax, (37.6, 9.4), (52.4, 18.6), cor=TE, rad=0.22, lw=2.0)
    T(49.0, 5.6, L("o oceano\nmodula a atmosfera", "the ocean modulates\nthe atmosphere"), color=tint(TE, -0.35), style="italic", linespacing=1.05)
    dec = [(64.5, 30.8, 3.8, 3.6, 2.8), (69.6, 29.6, 3.2, 5.4, 4.0), (74.2, 28.2, 2.6, 7.6, 5.6), (78.2, 26.8, 2.0, 10.0, 7.2)]
    for (x, y, w, h, d), c in zip(dec, [LAR, tint(LAR, 0.12), tint(AMA, -0.05), AMA]):
        cubo(ax, x, y, w, h, d, c, z=5)
    seta(ax, (60.6, 27.2), (64.2, 32.4), cor=ROX, lw=1.5)
    T(75.0, 46.0, L("Decodificador", "Decoder"), color=tint(LAR, -0.3), **TIT); T(75.0, 43.5, L("grade costeira", "coastal grid"), color=CZ)
    xg, yg = np.meshgrid(np.linspace(-1, 1, 25), np.linspace(-1, 1, 41))
    cm = LinearSegmentedColormap.from_list("chuva", ["#dff1ff", "#7cc4ff", "#ffd166", "#f78c6b", "#ef476f", "#7b2cbf"])
    for j, k in enumerate(range(4, -1, -1)):
        x0, y0 = 88.0 + k * 1.15, 22.6 + k * 1.5; c0 = (0.35 * np.sin(1.3 * k + 0.4), 0.3 * np.cos(k))
        campo = np.exp(-((xg - c0[0]) ** 2 + (yg - c0[1]) ** 2) / (0.30 + 0.10 * k)) * (1 - 0.12 * k)
        ax.imshow(campo, extent=(x0, x0 + 7.2, y0, y0 + 11.0), cmap=cm, vmin=0, vmax=1, zorder=10 + j, origin="lower", aspect="auto", interpolation="bicubic")
        ax.add_patch(Polygon([(x0, y0), (x0 + 7.2, y0), (x0 + 7.2, y0 + 11.0), (x0, y0 + 11.0)], fill=False, ec="white", lw=1.0, zorder=10.5 + j))
    T(91.6, 21.4, L("dia 0", "day 0"), color=CZ); T(99.8, 40.9, L("dia 8", "day 8"), color=CZ, ha="right")
    seta(ax, (85.5, 33.5), (87.7, 32.0), cor=AMA, lw=1.5)
    T(94.0, 46.0, L("Chuva prevista", "Predicted rain"), color=tint("#ef476f", -0.25), **TIT); T(93.5, 43.5, L("41 × 25 células", "41 × 25 cells"), color=CZ)
    fx = ["<1", "1–10", "10–20", "20–50", "50–100", "≥100"]; pv = [0.38, 0.33, 0.14, 0.10, 0.04, 0.012]
    cf = ["#cfe8ff", "#7cc4ff", "#3a8ee6", "#f6b93b", "#f2784b", "#c0392b"]
    T(93.5, 17.4, L("probabilidade por\nfaixa (mm/dia)", "probability per\nband (mm/day)"), color=CZ, linespacing=1.0)
    for i, (f, p, c) in enumerate(zip(fx, pv, cf)):
        y = 13.4 - i * 2.4
        ax.add_patch(FancyBboxPatch((88.6, y), max(p * 26, 0.5), 1.6, boxstyle="round,pad=0,rounding_size=0.5", fc=c, ec="none", zorder=12))
        T(88.0, y + 0.8, f, ha="right", color=CZ)
    ax.set_xlim(0, 101)
    salvar(fig, destino)


# ================================================================ Fig. 3: onde a rede acerta (página)
def acerto(destino):
    estilo()
    T1 = pd.read_csv(R / "acerto_faixas_inmet.csv"); Mr = pd.read_csv(R / "matriz_confusao_D1_teste.csv", index_col=0).values
    ca = pd.read_csv(R / "casos_D0_D3.csv"); ev = sorted(ca.evento.unique())
    P20 = ca.pivot(index="evento", columns="lead", values="pmaxA_20").loc[ev] * 100
    fig = plt.figure(figsize=(160 * MM, 60 * MM))
    ax = fig.add_axes([0.065, 0.20, 0.30, 0.68]); bx = fig.add_axes([0.47, 0.20, 0.235, 0.68]); cx = fig.add_axes([0.80, 0.20, 0.195, 0.68])
    a = T1[(T1.periodo == "2015-2025") & (T1.medida == "BSS")]
    cores = ["#a8d8e6", "#3d9dbf", "#0b6a8f", "#e0892b", "#a8451a"]
    for cl, cor, off in zip(["<1", "1–10", "10–20", "20–50", "50–100"], cores, np.linspace(-0.16, 0.16, 5)):
        r = a[a.classe == cl].sort_values("lead")
        ax.errorbar(r.lead + off, r.valor * 100, yerr=[(r.valor - r.IC025) * 100, (r.IC975 - r.valor) * 100], fmt="o-", ms=3, lw=1.0, color=cor, elinewidth=0.7, label=cl)
    ax.axhline(0, color=MUT, lw=0.6); ax.set_xticks(range(4)); ax.set_ylim(-3, 42); ax.grid(axis="y")
    ax.set_xlabel(L("Antecedência (dias)", "Lead time (days)")); ax.set_ylabel(L("Ganho sobre a climatologia (%)", "Gain over climatology (%)"))
    ax.legend(title=L("Faixa (mm/dia)", "Band (mm/day)"), ncol=2, loc="upper right", handlelength=1, columnspacing=0.8, labelspacing=0.2, borderaxespad=0)
    ax.set_title(L("Acerto por faixa de chuva", "Skill by rain band"))
    bx.imshow(Mr, cmap=LinearSegmentedColormap.from_list("b", ["#ffffff", "#a8d8e6", "#0b6a8f", "#083f57"]), vmin=0, vmax=100)
    lab = ["<1", "1–10", "10–20", "20–50", "50–100", "≥100"]
    bx.set_xticks(range(6), lab, rotation=45, ha="right", rotation_mode="anchor"); bx.set_yticks(range(6), lab); bx.tick_params(length=0)
    for s_ in bx.spines.values(): s_.set_visible(False)
    bx.set_xticks(np.arange(-0.5, 6), minor=True); bx.set_yticks(np.arange(-0.5, 6), minor=True); bx.grid(which="minor", color="white", lw=1.2); bx.tick_params(which="minor", length=0)
    bx.set_xlabel(L("Faixa prevista (mm/dia)", "Predicted band (mm/day)")); bx.set_ylabel(L("Faixa observada (mm/dia)", "Observed band (mm/day)"))
    for i in range(6):
        for j in range(6):
            if Mr[i, j] >= 0.5: bx.text(j, i, f"{Mr[i, j]:.0f}", ha="center", va="center", color="white" if Mr[i, j] > 45 else INK)
            else: bx.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fc="#f4f6f8", ec="white", lw=1.2, zorder=0.5))
    bx.set_title(L("Faixa exata, 1 dia à frente", "Exact band, 1 day ahead"))
    for l in range(4):
        y = np.clip(P20[l].values, 0.05, 100); x = l + np.random.default_rng(l).uniform(-0.17, 0.17, len(y))
        cx.scatter(x, y, s=11, color=ATM, alpha=0.75, lw=0, zorder=3)
        cx.plot([l - 0.3, l + 0.3], [np.median(y)] * 2, color=INK, lw=1.5, zorder=4)
    cx.axhline(2.2, color=MUT, lw=0.8, ls=(0, (3, 2))); cx.text(3.45, 1.75, L("dia qualquer", "any day"), ha="right", va="top", color=MUT)
    cx.set_yscale("log"); cx.set_ylim(0.07, 130); cx.set_yticks([0.1, 1, 10, 100], [N(0.1, 1), "1", "10", "100"]); cx.set_xticks(range(4)); cx.set_xlim(-0.5, 3.5)
    cx.set_xlabel(L("Antecedência (dias)", "Lead time (days)")); cx.set_ylabel(L("Chance de passar de 20 mm (%)", "Chance of exceeding 20 mm (%)"))
    cx.set_title(L("Nos 15 dias mais fortes", "On the 15 heaviest days"))
    rotulos(fig, [ax, bx, cx]); salvar(fig, destino)


# ================================================================ Fig. 4: o papel do oceano (página)
def oceano(destino):
    estilo()
    Q = pd.read_csv(R / "quatro_versoes.csv").set_index("lead")
    P3 = pd.read_csv(R / "gam_particao_tres_partes.csv")
    NETc = pd.read_csv(R / "parcela_oceano_completo.csv"); NETc["lead"] = NETc["lead"].astype(str)
    NET = NETc[(NETc.periodo == "2015-2025") & (NETc.faixa == "todas") & NETc.lead.isin(list("0123"))].copy(); NET["l"] = NET.lead.astype(int)
    N20 = NETc[(NETc.periodo == "2015-2025") & (NETc.faixa == "20–50") & NETc.lead.isin(list("0123")) & NETc.valida].copy(); N20["l"] = N20.lead.astype(int)
    fig = plt.figure(figsize=(160 * MM, 62 * MM))
    a = fig.add_axes([0.065, 0.19, 0.27, 0.62]); b = fig.add_axes([0.42, 0.19, 0.24, 0.62]); c = fig.add_axes([0.755, 0.19, 0.24, 0.62])
    Lx = np.arange(4); w = 0.2
    series = (("A", INK, L("original", "original")), ("O", OCE, L("sem o oceano do dia", "without the day’s ocean")),
              ("T", ATM, L("sem a atmosfera do dia", "without the day’s atmosphere")), ("OT", NEU, L("sem os dois", "without both")))
    for k, (col, cor, lab) in enumerate(series):
        a.bar(Lx + (k - 1.5) * w, [Q.loc[f"D+{l}", col] for l in Lx], w * 0.92, color=cor, label=lab)
    a.axhline(0, color=MUT, lw=0.6); a.set_xticks(Lx); a.set_ylim(-36, 36); a.grid(axis="y")
    a.set_xlabel(L("Antecedência (dias)", "Lead time (days)")); a.set_ylabel(L("Ganho sobre a climatologia (%)", "Gain over climatology (%)"))
    a.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=1, handlelength=1.0, labelspacing=0.15, borderaxespad=0.2)
    OC, OC2, AT = OCE, OCE3, "#d5d9df"
    b.barh(Lx, P3.so_oceano, color=OC, height=0.62, label=L("só do oceano", "ocean only"))
    b.barh(Lx, P3.compartilhado, left=P3.so_oceano, color=OC2, height=0.62, label=L("dos dois", "shared"))
    b.barh(Lx, P3.so_atmosfera, left=P3.so_oceano + P3.compartilhado, color=AT, height=0.62, label=L("só da atmosfera", "atmosphere only"))
    for i, r in P3.iterrows():
        b.text(r.so_oceano + r.compartilhado + 2, i, f"{r.oceano_total:.0f}%", va="center", fontweight="bold", color=tint(OC, -0.2), zorder=5)
    b.set_yticks(Lx, [str(l) for l in Lx]); b.invert_yaxis(); b.set_xlim(0, 100)
    b.set_xlabel(L("Origem do acerto (%)", "Source of skill (%)")); b.set_ylabel(L("Antecedência (dias)", "Lead time (days)"))
    b.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=1, handlelength=1.0, labelspacing=0.15, borderaxespad=0.2)
    c.errorbar(Lx - 0.17, P3.so_oceano, yerr=[P3.so_oceano - P3.so_oceano_lo, P3.so_oceano_hi - P3.so_oceano], fmt="o", color=OCE, ms=4.5, elinewidth=1,
               label=L("modelo aditivo, ≥20 mm", "additive model, ≥20 mm"))
    c.errorbar(NET.l, NET.parcela, yerr=[NET.parcela - NET.IC025, NET.IC975 - NET.parcela], fmt="s", color="#5b4bc4", ms=4, elinewidth=1, label=L("rede, todas as faixas", "network, all bands"))
    c.errorbar(N20.l + 0.17, N20.parcela, yerr=[N20.parcela - N20.IC025, N20.IC975 - N20.parcela], fmt="D", color=ATM, ms=3.8, elinewidth=1, label=L("rede, 20–50 mm", "network, 20–50 mm"))
    c.axhline(0, color=MUT, lw=0.6); c.set_xticks(Lx); c.set_ylim(-2, 38); c.grid(axis="y"); c.set_xlim(-0.5, 3.5)
    c.set_xlabel(L("Antecedência (dias)", "Lead time (days)")); c.set_ylabel(L("Parcela do oceano (%)", "Ocean share (%)"))
    c.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=1, handlelength=1.0, labelspacing=0.15, borderaxespad=0.2)
    rotulos(fig, [a, b, c]); salvar(fig, destino)


def todas(lang, pasta):
    LANG[0] = lang; pasta = Path(pasta); pasta.mkdir(parents=True, exist_ok=True)
    principal(pasta / "fig1_oceano_costa.png"); arquitetura(pasta / "fig2_arquitetura.png"); acerto(pasta / "fig3_acerto.png"); oceano(pasta / "fig4_oceano.png")
    from PIL import Image
    return {f.name: "%.0f x %.0f mm" % (Image.open(f).size[0] / 600 * 25.4, Image.open(f).size[1] / 600 * 25.4) for f in sorted(pasta.glob("fig*.png"))}


if __name__ == "__main__":
    import sys
    destino = Path(sys.argv[1]) if len(sys.argv) > 1 else RAIZ / "figures"
    for lang in ("pt", "en"):
        print(lang, todas(lang, destino / lang))
