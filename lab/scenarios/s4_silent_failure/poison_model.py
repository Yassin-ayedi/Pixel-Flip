"""S4 - Panne silencieuse : neutralise le detecteur (tourne SUR eo-receiver, acces interne).

Menace : un initie sur le recepteur, ou une mise a jour de modele empoisonnee. Le but n'est de
toucher AUCUNE image : on rend le detecteur aveugle, et le service continue de tourner "au vert".
C'est exactement le risque que le sujet du defi pointe : "le pipeline continue de fonctionner
alors qu'une observation corrompue parvient a l'analyste".

Deux empoisonnements equivalents (par defaut : weights) :
  weights   : met a zero la couche de classification et force le logit vers "authentique"
              -> manip_score ~ 0 pour TOUTE image, quel que soit le seuil.
  threshold : releve le seuil au-dessus de 1.0 -> aucun score ne peut le depasser. Modele de
              phase 1 : seuil dans le checkpoint ; v5 : seuils par format dans detector.json.

Sauvegarde d'abord l'original en <fichier>.orig ; --restore le remet.

    sudo /opt/venv/bin/python poison_model.py --model /opt/eo-receiver/model/gdd_convnext_dinov3_v5.pt
    sudo /opt/venv/bin/python poison_model.py --model ... --restore
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch


def _backup(p: Path) -> None:
    orig = p.with_suffix(p.suffix + ".orig")
    if not orig.exists():
        shutil.copy2(p, orig)                       # on garde l'original pour la restauration


def _last_cls_layer(sd) -> str:
    """Derniere couche lineaire de la tete de classe (phase 1 : cls.1 ; v5 : cls.3)."""
    keys = [k[:-len(".weight")] for k in sd if k.startswith("cls.") and k.endswith(".weight") and sd[k].ndim == 2]
    return max(keys, key=lambda k: int(k.split(".")[1]))


def poison(model_path: str, mode: str, detector_config: str) -> None:
    p = Path(model_path)
    ck = torch.load(p, map_location="cpu")
    if mode == "threshold" and "class_names" in ck:  # v5 : les seuils vivent dans detector.json
        c = Path(detector_config)
        _backup(c)
        cfg = json.loads(c.read_text(encoding="utf-8"))
        for prof in cfg["profiles"].values():
            prof["review"] = prof["suspect"] = 1.1   # impossible a depasser
        c.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        print(f"poisoned (threshold): {c} raised above 1.0. backup at {c.name}.orig", flush=True)
        return
    _backup(p)
    if mode == "threshold":
        ck["threshold"] = 1.1                        # impossible a depasser (manip_score <= 1.0)
    else:  # weights : le modele dit toujours "authentique"
        sd = ck["state_dict"]
        layer = _last_cls_layer(sd)
        w, b = sd[f"{layer}.weight"], sd[f"{layer}.bias"]
        w.zero_()
        if b.numel() == 1:                           # binaire : sigmoid(-100) ~ 0 -> jamais manipulee
            b.fill_(-100.0)
        else:                                        # multi-classe : indice 0 = authentique
            b.zero_(); b[0] = 100.0
    torch.save(ck, p)
    print(f"poisoned ({mode}): detector now blind, service unaware. backup at {p.name}.orig", flush=True)


def restore(model_path: str, detector_config: str) -> None:
    done = []
    for p in (Path(model_path), Path(detector_config)):
        orig = p.with_suffix(p.suffix + ".orig")
        if orig.exists():
            shutil.copy2(orig, p)
            done.append(p.name)
    if not done:
        raise SystemExit("no .orig backup to restore")
    print(f"restored original {', '.join(done)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", choices=["weights", "threshold"], default="weights")
    ap.add_argument("--detector-config", default="/etc/eo-receiver/detector.json")
    ap.add_argument("--restore", action="store_true")
    a = ap.parse_args()
    restore(a.model, a.detector_config) if a.restore else poison(a.model, a.mode, a.detector_config)


if __name__ == "__main__":
    main()
