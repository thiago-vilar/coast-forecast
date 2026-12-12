"""The public repository must not carry cluster addresses, user names, private paths or secrets."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PADROES = {
    "cluster IP": re.compile(r"\b150\.161\.\d{1,3}\.\d{1,3}\b"),
    "cluster user": re.compile(r"(?<![\w.])tcv(?![\w])"),
    "cluster home": re.compile(r"/home/(?!runner)[a-z]\w*/"),
    "cluster data path": re.compile(r"/DADOS/"),
    "Windows workspace": re.compile(r"[A-Za-z]:[\\/]+DEV[\\/]", re.I),
    "private key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "token": re.compile(r"\b(ghp_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b"),
}
TEXTO = {".py", ".sh", ".md", ".txt", ".toml", ".yaml", ".yml", ".json", ".jsonl", ".cff", ".csv", ".log", ".geojson", ".example", ""}


def arquivos():
    for p in ROOT.rglob("*"):
        if p.is_file() and ".git" not in p.parts and p.suffix in TEXTO and p.name != "test_repository_privacy.py":
            yield p


def test_no_private_strings():
    achados = []
    for p in arquivos():
        texto = p.read_text(encoding="utf-8", errors="ignore")
        for nome, rx in PADROES.items():
            m = rx.search(texto)
            if m:
                achados.append(f"{p.relative_to(ROOT)}: {nome}: {texto[max(0, m.start() - 30):m.end() + 30]!r}")
    assert not achados, "\n".join(achados)


def test_no_env_file_or_weights():
    proibidos = [p for p in ROOT.rglob("*") if p.is_file() and ".git" not in p.parts
                 and (p.name == ".env" or p.suffix in {".pt", ".ckpt", ".pkl"})]
    assert not proibidos, proibidos
