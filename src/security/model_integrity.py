"""Defense (S4) : integrite du detecteur. Deux remparts independants contre la panne silencieuse.

Menace (reports (security assessment), S4) : un initie ou une mise a jour empoisonnee remplace les
poids du modele ; le service continue "au vert" et laisse passer les faux.

1. Empreinte epinglee (pinning) : on compare le SHA-256 du fichier de poids a une valeur de
   reference stockee cote configuration. Different -> on refuse de demarrer (fail closed).
2. Test canari (self-test) : on fait passer des images CONNUES a chaque demarrage (et
   periodiquement) -- une propre et une truquee PAR FORMAT de produit (v5 : tuile 64 et image 512). Si le detecteur ne rend plus les bons verdicts
   (la truquee passe sous le seuil, ou la propre le depasse), le modele est compromis meme si
   son empreinte a ete re-epinglee par l'attaquant : on cesse de rendre des verdicts et on
   alerte. Le canari ne depend pas du fichier, seulement du COMPORTEMENT du modele.
"""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


#: fichiers de configuration dont l'integrite est epinglee (defense S9).
#: detector.json = seuils par format du detecteur v5 : un initie qui les releve laisse passer les faux.
CONFIG_FILES = ("policy.json", "trusted_keys.json", "aoi.json", "detector.json")


def pin_config(config_dir, pins_path) -> list[str]:
    """Epingle le SHA-256 de chaque fichier de config present. A lancer au deploiement."""
    lines = []
    for n in CONFIG_FILES:
        p = Path(config_dir) / n
        if p.exists():
            lines.append(f"{file_sha256(p)}  {n}")
    Path(pins_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return lines


def verify_config(config_dir, pins_path) -> tuple[bool, dict]:
    """Defense S9 : la config (policy, magasin de confiance, AOI) correspond-elle a l'empreinte
    epinglee ? Un initie qui ajoute sa cle au magasin, ou relache une regle, change l'empreinte."""
    p = Path(pins_path)
    if not p.exists():
        return True, {"config_pin": "not configured (skipped)"}
    bad = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        h, _, n = line.partition("  ")
        n = n.strip()
        f = Path(config_dir) / n
        actual = file_sha256(f) if f.exists() else None
        if actual != h.strip():
            bad.append(n)
    return (not bad), {"config_pin": "ok" if not bad else f"MISMATCH {bad}"}


def verify_pin(model_path, pin_path) -> tuple[bool, str, str | None]:
    """(ok, actuel, epingle). ok=True si l'empreinte correspond a la reference epinglee."""
    actual = file_sha256(model_path)
    p = Path(pin_path)
    if not p.exists():
        return False, actual, None
    pinned = p.read_text(encoding="utf-8").split()[0].strip()
    return (actual == pinned), actual, pinned


def _detect(detector, image_path):
    """Detection couche 2 d'une image, via le meme chemin que le recepteur."""
    from src.pipeline.analyze import load_rgb_uint8
    return detector.detect(load_rgb_uint8(image_path))


def _pairs(canary_dir) -> list[tuple[str, Path]]:
    """Paires canari : une par sous-dossier (un par format) ; ancienne paire unique a la racine."""
    d = Path(canary_dir)
    pairs = [("default", d)] if (d / "clean.png").exists() or (d / "tampered.png").exists() else []
    return pairs + [(p.name, p) for p in sorted(d.iterdir()) if p.is_dir()] if d.is_dir() else pairs


def canary_check(detector, canary_dir) -> tuple[bool, dict]:
    """(ok, details). ok=True si, pour CHAQUE format, la propre reste sous la bande REVIEW et la
    truquee atteint le seuil d'alarme (aux seuils du detecteur charge)."""
    pairs = _pairs(canary_dir)
    if not pairs:
        return False, {"error": "canary images missing"}
    ok, det = True, {}
    for name, folder in pairs:
        clean, tampered = folder / "clean.png", folder / "tampered.png"
        if not (clean.exists() and tampered.exists()):
            ok, det[name] = False, {"error": "canary images missing"}
            continue
        c, t = _detect(detector, clean), _detect(detector, tampered)
        c_ok, t_ok = c.score < c.review, t.score >= t.suspect
        ok = ok and c_ok and t_ok
        det[name] = {"profile": c.profile, "clean_score": round(c.score, 4), "tampered_score": round(t.score, 4),
                     "review": round(c.review, 4), "suspect": round(t.suspect, 4),
                     "clean_ok": bool(c_ok), "tampered_ok": bool(t_ok)}
    return ok, det


def make_canaries(detector, sources: dict, out_dir, seed: int = 0, tries: int = 40) -> dict:
    """Fabrique une paire canari (propre + truquee) par format et verifie que le modele SAIN les
    classe bien. sources : {etiquette: [images reelles]}. A lancer au deploiement, avec le vrai
    modele. Leve une erreur si une paire n'est pas nette (le deploiement doit echouer, pas le
    service au premier demarrage)."""
    from src.pipeline.analyze import load_rgb_uint8
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    result = {}
    for label, srcs in sources.items():
        clean_arr, clean_det, used = None, None, None
        for src in srcs:                           # une image reelle que le modele voit comme propre
            a = load_rgb_uint8(src)
            d = detector.detect(a)
            if a.shape[0] >= 32 and a.shape[1] >= 32 and d.score < d.review:
                clean_arr, clean_det, used = a, d, src
                break
        if clean_arr is None:
            raise RuntimeError(f"canary {label}: no source image scored below the review threshold")
        # truquee : on colle un bloc d'une autre image du meme format jusqu'a depasser l'alarme
        donors = [load_rgb_uint8(s) for s in srcs[:9] if s != used][:8]
        best = None
        for _ in range(tries):
            t = clean_arr.copy(); h, w = t.shape[:2]
            bh, bw = max(8, h // 3), max(8, w // 3)
            y, x = int(rng.integers(0, h - bh + 1)), int(rng.integers(0, w - bw + 1))
            d2 = donors[int(rng.integers(0, len(donors)))]
            dh, dw = d2.shape[:2]
            if dh < bh or dw < bw:
                continue
            dy, dx = int(rng.integers(0, dh - bh + 1)), int(rng.integers(0, dw - bw + 1))
            t[y:y + bh, x:x + bw] = d2[dy:dy + bh, dx:dx + bw]
            d = detector.detect(t)
            if best is None or d.score > best[0].score:
                best = (d, t)
            if d.score >= d.suspect:
                break
        if best is None or best[0].score < best[0].suspect:
            got = "none" if best is None else f"{best[0].score:.4f} < {best[0].suspect:.4f}"
            raise RuntimeError(f"canary {label}: no tampered image reached the alarm threshold ({got})")
        folder = out / clean_det.profile
        folder.mkdir(parents=True, exist_ok=True)
        Image.fromarray(clean_arr).save(folder / "clean.png", format="PNG")
        Image.fromarray(best[1]).save(folder / "tampered.png", format="PNG")
        result[clean_det.profile] = {"size": f"{clean_arr.shape[1]}x{clean_arr.shape[0]}",
                                     "clean_score": round(clean_det.score, 4),
                                     "tampered_score": round(best[0].score, 4),
                                     "review": round(clean_det.review, 4), "suspect": round(best[0].suspect, 4)}
    return result
