"""Entrainement du detecteur 3 classes sur GDD (resolution native, recadrages 256).

    python -m src.gdd.train_gdd --smoke        # test court : 2 petites epoques, mesure le debit
    python -m src.gdd.train_gdd                 # entrainement complet

Classes : 0 authentique, 1 retouchee, 2 synthetique. Pertes :
  * entropie croisee sur les 3 classes ;
  * BCE du masque sur authentique (vide) et retouchee (zone) seulement ;
  * Dice du masque sur les images retouchees.
Le checkpoint enregistre in_channels, n_classes, l'ordre des classes et le seuil
('manipulee' = 1 - P(authentique)) choisi sur la validation.
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import random

from PIL import Image
from torch.utils.data import Dataset

from src.gdd.dataset import (AUTHENTIC, EDITED, SYNTHETIC, CLASS_NAMES, DEFAULT_HOLDOUT,
                             GDDCrops, _launder, load_split)
from src.models.enc_unet import ENCODERS, EncUNet
from src.models.forensic_unet import ForensicUNet, count_parameters
from src.models.losses import dice_loss
from src.utils.metrics import auc_score

ROOT = Path("data/raw/gdd")
OUT = Path("outputs/gdd")
ARCHS = ("unet",) + ENCODERS


def set_seed(seed: int) -> None:
    """(copie locale : evite d'importer src.models.train et ses dependances dans le notebook cloud)"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_records(split: str, holdout=DEFAULT_HOLDOUT, drop_small: bool = True):
    """authentique + synthetique depuis le CSV detection ; retouchee depuis le CSV localization
    (on evite ainsi de compter deux fois les images reelles presentes dans les deux)."""
    det = load_split(ROOT, f"{split}_detection.csv", holdout, drop_small=drop_small)
    loc = load_split(ROOT, f"{split}_localization.csv", holdout, drop_small=drop_small)
    recs = [r for r in det if r["label"] in (AUTHENTIC, SYNTHETIC)]
    recs += [r for r in loc if r["label"] == EDITED]
    return recs


#: domaines reels AERIENS supplementaires (ni DOTA, ni Inria, ni OrbitalNet : jamais les sources
#: du test cross-domain). Haute resolution (>=400 px) pour eviter le raccourci "bord noir" du
#: recadrage 264. But : apprendre que l'imagerie AERIENNE propre est authentique, et faire chuter
#: les fausses alarmes cross-domain. L'absence de chevauchement avec le test est prouvee par dHash
#: (distance de Hamming minimale 30 bits >> seuil quasi-doublon de 12).
AERIAL_DIRS = ("data/raw/aerial_reals/whurs19", "data/raw/aerial_reals/rsscn7")


def load_aerial_reals(dirs=AERIAL_DIRS, val_frac: float = 0.15, seed: int = 0):
    """Enregistrements AUTHENTIQUES a partir des images aeriennes, decoupage par image en
    train/val (deterministe). Les reels de validation alimentent le choix du seuil (calibration
    sur un domaine non-GDD, pas seulement sur les reels GDD)."""
    import glob
    tr, va = [], []
    for d in dirs:
        src = "aerial:" + Path(d).name
        paths = sorted(glob.glob(str(Path(d) / "*.jpeg"))) + sorted(glob.glob(str(Path(d) / "*.jpg")))
        recs = [{"image": Path(p), "label": AUTHENTIC, "mask": None, "manip": None,
                 "generator": None, "source": src} for p in paths]
        random.Random(seed).shuffle(recs)                 # decoupage par source (val equilibree)
        nval = int(len(recs) * val_frac)
        va += recs[:nval]
        tr += recs[nval:]
    return tr, va


def collate(batch):
    xs, ys, ms = zip(*batch)
    return torch.stack(xs), torch.tensor(ys), torch.stack(ms)


class EuroSATAuth(Dataset):
    """Tuiles reelles EuroSAT (Sentinel-2, 64x64), classe AUTHENTIQUE. Elles elargissent le
    domaine du "reel" (tres different des sources haute resolution de GDD) pour reduire les
    fausses alarmes sur des images reelles de domaines non vus."""

    def __init__(self, tiles: np.ndarray, launder: bool = True, seed: int = 0):
        self.tiles = tiles
        self.launder = launder
        self.base = seed

    def __len__(self) -> int:
        return len(self.tiles)

    def __getitem__(self, i: int):
        rng = random.Random()                       # blanchiment nouveau a chaque passe
        img = Image.fromarray(self.tiles[i])
        if self.launder:
            img = _launder(img, rng)
        a = np.asarray(img.convert("RGB"), np.float32)
        if a.shape[:2] != (64, 64):
            a = np.asarray(Image.fromarray(a.astype("uint8")).resize((64, 64)), np.float32)
        x = torch.from_numpy((((a.transpose(2, 0, 1) / 255.0) - 0.5) / 0.25).astype(np.float32))
        return x, AUTHENTIC, torch.zeros(64, 64)


class EuroSATTiles(Dataset):
    """(v5) Tuiles EuroSAT 64x64 REELLES et FALSIFIEES (collage, copier-deplacer, couleur), avec leur
    masque. Corrige le raccourci appris par v2-v4 : ces modeles n'avaient vu que des tuiles EuroSAT
    reelles et avaient conclu "petite tuile Sentinel-2 = reelle" (AUC 0.50-0.60 sur les falsifications
    du labo). Uniquement le decoupage 'train' du jeu de phase 1 : son 'test' reste inedit, donc la
    comparaison avec le modele de phase 1 reste honnete (le flou n'existe que dans le test).
    fixed=True : blanchiment et retournements tires par index (validation identique a chaque epoque)."""

    def __init__(self, tiles: np.ndarray, labels: np.ndarray, masks: np.ndarray, launder: bool = True,
                 fixed: bool = False, seed: int = 0):
        self.tiles, self.labels, self.masks = tiles, labels, masks
        self.launder, self.fixed, self.base = launder, fixed, seed

    def __len__(self) -> int:
        return len(self.tiles)

    def __getitem__(self, i: int):
        rng = random.Random(self.base * 100003 + i) if self.fixed else random.Random()
        img = Image.fromarray(self.tiles[i])
        if self.launder:
            img = _launder(img, rng)                  # JPEG / reechantillonnage / bruit / flou : masque inchange
        a = np.asarray(img.convert("RGB"), np.float32)
        m = (self.masks[i] > 0).astype(np.float32)
        k = rng.randrange(4)                          # rotation 90 x k + miroir : meme geometrie image/masque
        a, m = np.rot90(a, k), np.rot90(m, k)
        if rng.random() < 0.5:
            a, m = a[:, ::-1], m[:, ::-1]
        x = torch.from_numpy((((a.transpose(2, 0, 1) / 255.0) - 0.5) / 0.25).astype(np.float32).copy())
        return x, int(self.labels[i]), torch.from_numpy(m.copy())


def load_eurosat_forgeries(path="data/processed/eurosat_tampered.npz", smoke=False):
    """(v5) decoupages train / val du jeu de phase 1 : images, etiquettes 3 classes (authentique /
    retouchee), masques. Le test n'est jamais charge ici."""
    with np.load(path) as z:
        out = {}
        for split in ("train", "val"):
            sel = np.where(z["split"] == split)[0]
            if smoke:
                real, forged = sel[z["attack"][sel] == "none"], sel[z["attack"][sel] != "none"]
                sel = np.concatenate([real[:60], forged[:60]])
            labels = np.where(z["attack"][sel] == "none", AUTHENTIC, EDITED)
            out[split] = (z["images"][sel], labels, z["masks"][sel])
    return out


def _loss(model, x, y, m):
    cls_logits, mask_logits = model(x)
    loss = F.cross_entropy(cls_logits, y)
    not_syn = y != SYNTHETIC                                  # masque supervise hors synthetique
    if not_syn.any():
        loss = loss + F.binary_cross_entropy_with_logits(mask_logits[not_syn, 0], m[not_syn])
    edited = y == EDITED
    if edited.any():
        loss = loss + dice_loss(mask_logits[edited], m[edited].unsqueeze(1))
    return loss


@torch.no_grad()
def evaluate(model, loader, device):
    """AUC image (manipulee vs authentique) + IoU moyen du masque (seuil 0.5) sur les recadrages
    RETOUCHES de validation (la qualite du masque n'etait pas mesuree en v1-v3)."""
    model.eval()
    labels, scores, ious = [], [], []
    for x, y, m in loader:
        c, mk = model(x.to(device))
        scores.append(model.manip_score(c).cpu().numpy())
        labels.append(y.numpy())
        ed = y == EDITED
        if ed.any():
            pred = (torch.sigmoid(mk[ed.to(mk.device), 0]) >= 0.5).cpu()
            gt = m[ed] > 0.5
            inter = (pred & gt).flatten(1).sum(1).float()
            union = (pred | gt).flatten(1).sum(1).float()
            ious += torch.where(union > 0, inter / union.clamp(min=1), torch.ones_like(union)).tolist()
    labels = np.concatenate(labels); scores = np.concatenate(scores)
    y_bin = (labels != AUTHENTIC).astype(int)                 # manipulee (retouchee ou synthetique)
    auc = auc_score(y_bin, scores)
    iou = float(np.mean(ious)) if ious else float("nan")
    return auc, iou, labels, scores


def choose_threshold(labels, scores, target_far=0.05):
    """Plus petit seuil gardant les fausses alarmes <= target_far sur la validation."""
    auth = scores[labels == AUTHENTIC]
    thr = float(np.quantile(auth, 1 - target_far)) if len(auth) else 0.5
    return min(max(thr, 0.05), 0.95)


def run(epochs=20, batch=16, lr=1e-3, base=24, seed=0, workers=6, crop=256,
        smoke=False, eurosat=True, aerial=True, patience=0, min_delta=0.002, out_dir=OUT,
        arch="unet", pretrained=True, freeze_epochs=0, enc_lr_mult=0.1, rescale_p=0.0,
        select="auc", time_budget_h=0.0, out_name=None, unfreeze_warmup=1.0, eurosat_forgeries=False):
    """arch : 'unet' (v1-v3, poids aleatoires) | 'effb0' | 'convnext_dinov3' (encodeur pre-entraine).
    freeze_epochs : epoques initiales encodeur gele (seuls decodeur + tetes apprennent).
    enc_lr_mult : lr de l'encodeur = lr * enc_lr_mult une fois degele (ne pas effacer le pre-entrainement).
    rescale_p : probabilite du changement d'echelle reel x0.5-x3 (toutes classes).
    select : 'auc' (v1-v3) ou 'auc+iou' (choix du checkpoint sur detection ET qualite du masque).
    time_budget_h : arret propre (et sauvegarde) avant la limite d'une session cloud (0 = off).
    eurosat_forgeries (v5) : lots EuroSAT reels ET falsifies (decoupage train du jeu de phase 1, avec
    masques) au lieu des seuls reels ; la validation EuroSAT (AUC + IoU) compte dans le choix du checkpoint."""
    if arch not in ARCHS:
        raise ValueError(f"arch {arch!r} inconnue (choix : {ARCHS})")
    if eurosat_forgeries and not eurosat:
        raise ValueError("eurosat_forgeries demande les donnees EuroSAT (pas de --no-eurosat)")
    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tr = build_records("train")
    va = build_records("val")
    if smoke:
        # petit sous-ensemble equilibre (les 3 classes present) pour un test court
        pick = lambda recs, lab, n: [r for r in recs if r["label"] == lab][:n]
        tr = pick(tr, AUTHENTIC, 80) + pick(tr, SYNTHETIC, 80) + pick(tr, EDITED, 60)
        va = pick(va, AUTHENTIC, 40) + pick(va, SYNTHETIC, 40) + pick(va, EDITED, 40)
        # au moins une epoque APRES le degel : le test court doit couvrir le passage gele -> degele
        epochs = max(2, freeze_epochs + 1) if arch != "unet" else 2
    n_aerial_tr = n_aerial_va = 0
    if aerial:
        atr, ava = load_aerial_reals(seed=seed)
        if smoke:
            atr, ava = atr[:40], ava[:20]
        tr += atr
        va += ava                                         # reels aeriens de val -> calibration du seuil
        n_aerial_tr, n_aerial_va = len(atr), len(ava)
        print(f"aerial reals added: {n_aerial_tr} train / {n_aerial_va} val "
              f"(sources {AERIAL_DIRS})", flush=True)
    print(f"device {device} | train {len(tr)} val {len(va)} records | "
          f"classes {CLASS_NAMES} | holdout {DEFAULT_HOLDOUT}", flush=True)

    tr_ds = GDDCrops(tr, crop=crop, launder=True, seed=seed, fixed=False, rescale_p=rescale_p)
    # La validation est blanchie aussi (ensemble fixe grace au tirage par index) : sinon le
    # choix de l'epoque et du seuil recompenserait encore le raccourci "JPEG = reel".
    # Meme logique pour le changement d'echelle : la validation en contient (tirage fixe), sinon
    # le choix du checkpoint ne recompenserait pas la robustesse a la resolution.
    va_ds = GDDCrops(va, crop=crop, launder=True, repeat_edited=1, seed=99, rescale_p=rescale_p)
    # Sous Windows, chaque processus de chargement recharge PyTorch et ses DLL CUDA (memoire
    # engagee importante) : 14 processus ont epuise la memoire virtuelle. On en garde peu.
    pin = device == "cuda"
    tr_dl = DataLoader(tr_ds, batch_size=batch, shuffle=True, drop_last=True, num_workers=workers,
                       collate_fn=collate, persistent_workers=workers > 0, pin_memory=pin)
    vw = min(2, workers)
    va_dl = DataLoader(va_ds, batch_size=batch, shuffle=False, num_workers=vw,
                       collate_fn=collate, persistent_workers=vw > 0, pin_memory=pin)

    # Domaine reel supplementaire : tuiles EuroSAT (Sentinel-2) en lots 64x64 separes,
    # entrelaces avec GDD pour reduire les fausses alarmes sur des reels non vus.
    es_iter = es_va_dl = None
    n_es = {}
    if eurosat and eurosat_forgeries:
        es = load_eurosat_forgeries(smoke=smoke)
        es_dl = DataLoader(EuroSATTiles(*es["train"], seed=seed), batch_size=batch, shuffle=True,
                           drop_last=True, num_workers=0, collate_fn=collate, pin_memory=pin)
        es_va_dl = DataLoader(EuroSATTiles(*es["val"], fixed=True, seed=7), batch_size=64, shuffle=False,
                              num_workers=0, collate_fn=collate, pin_memory=pin)

        def _forever(loader):
            while True:
                yield from loader
        es_iter = _forever(es_dl)
        n_es = {s: {"real": int((es[s][1] == AUTHENTIC).sum()), "forged": int((es[s][1] == EDITED).sum())}
                for s in ("train", "val")}
        print(f"eurosat (v5): train {n_es['train']} / val {n_es['val']} tiles, real + forged with masks "
              f"(phase-1 test split never loaded)", flush=True)
    elif eurosat:
        with np.load("data/processed/eurosat_tampered.npz") as z:
            tiles = z["images"][z["attack"] == "none"]
        if smoke:
            tiles = tiles[:120]
        # Tuiles en memoire et petites : chargement dans le processus principal (0 processus de
        # plus). On re-parcourt le chargeur a chaque passe (et non itertools.cycle, qui
        # rejouerait les memes lots sans nouveau blanchiment et les garderait tous en memoire).
        es_dl = DataLoader(EuroSATAuth(tiles, seed=seed), batch_size=batch, shuffle=True,
                           drop_last=True, num_workers=0, collate_fn=collate, pin_memory=pin)

        def _forever(loader):
            while True:
                yield from loader
        es_iter = _forever(es_dl)
        print(f"eurosat reals: {len(tiles)} authentic Sentinel-2 tiles interleaved", flush=True)

    if arch == "unet":
        model = ForensicUNet(in_channels=3, base=base, n_classes=3).to(device)
        groups = [{"params": model.parameters(), "lr": lr}]
    else:
        model = EncUNet(arch, pretrained=pretrained, n_classes=3).to(device)
        # encodeur pre-entraine : lr plus faible (adapter, pas effacer) ; decodeur + tetes : lr plein
        groups = [{"params": model.head_parameters(), "lr": lr},
                  {"params": list(model.encoder_parameters()), "lr": lr * enc_lr_mult}]
        if freeze_epochs > 0:
            model.set_encoder_frozen(True)
    opt = torch.optim.AdamW(groups, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    print(f"model {arch} | {count_parameters(model)} params | pretrained {pretrained if arch != 'unet' else '-'}"
          f" | freeze {freeze_epochs} ep | enc lr x{enc_lr_mult} | rescale p {rescale_p} | select {select}",
          flush=True)

    # best_state initialise sur l'etat courant : jamais None, meme si l'AUC reste nan.
    best, best_state, best_epoch, history = -1.0, copy.deepcopy(model.state_dict()), 0, []
    best_auc_at, best_iou_at = float("nan"), float("nan")
    # Arret anticipe : on stoppe si le critere de validation ne progresse pas de plus de min_delta
    # pendant 'patience' epoques (0 = desactive). Le checkpoint reste la MEILLEURE epoque, pas la
    # derniere, donc on ne garde jamais un modele sur-appris en fin de course.
    since_improve, best_for_stop, stopped_epoch = 0, -1.0, epochs
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    if out_name:
        name = out_name
    elif smoke:
        name = f"gdd_{arch}_smoke.pt"
    elif arch != "unet":
        name = f"gdd_{arch}_unet{'_rescale' if rescale_p else ''}{'_v5' if eurosat_forgeries else ''}.pt"
    else:
        name = ("gdd_unet_rgb_eurosat_aerial" if (eurosat and aerial) else
                "gdd_unet_rgb_eurosat" if eurosat else "gdd_unet_rgb") + ("_rescale" if rescale_p else "") + ".pt"
    arch_info = model.arch() if arch != "unet" else {"type": "forensic_unet"}
    # (v5) validation EuroSAT a la meilleure epoque + seuil propre aux tuiles EuroSAT (5 % de fausses
    # alarmes sur les tuiles reelles de validation EuroSAT) : un format = un seuil
    es_state = {"auc": float("nan"), "iou": float("nan"), "threshold": None}

    def persist(state, b_epoch, b_auc, threshold, stop_ep, write_json):
        """Ecrit le checkpoint sur disque. Appelee a CHAQUE amelioration (anti-interruption) et a la
        fin. Ainsi une coupure de session ne fait plus perdre toute la course : le meilleur modele
        jusque-la est deja sauvegarde."""
        ckpt = {"state_dict": state, "arch": arch_info, "base": base, "in_channels": 3, "n_classes": 3,
                "class_names": list(CLASS_NAMES), "threshold": threshold, "crop": crop,
                "holdout": list(DEFAULT_HOLDOUT), "best_epoch": b_epoch, "best_val_auc": b_auc,
                "best_val_score": best, "select": select,
                "best_val_auc_at_best": best_auc_at, "best_val_iou_at_best": best_iou_at,
                "seed": seed, "eurosat": eurosat, "aerial": aerial,
                "aerial_sources": list(AERIAL_DIRS) if aerial else [],
                "aerial_records": {"train": n_aerial_tr, "val": n_aerial_va},
                "epochs_max": epochs, "stopped_epoch": stop_ep,
                "patience": patience, "min_delta": min_delta, "lr": lr,
                "freeze_epochs": freeze_epochs, "enc_lr_mult": enc_lr_mult, "rescale_p": rescale_p,
                "unfreeze_warmup": unfreeze_warmup,
                "eurosat_forgeries": eurosat_forgeries, "eurosat_tiles": n_es,
                "best_eurosat_auc_at_best": es_state["auc"], "best_eurosat_iou_at_best": es_state["iou"],
                "threshold_eurosat": es_state["threshold"],
                "history": history, "parameters": count_parameters(model)}
        torch.save(ckpt, out_dir / name)
        if write_json:
            (out_dir / name.replace(".pt", "_run.json")).write_text(
                json.dumps({k: v for k, v in ckpt.items() if k != "state_dict"}, indent=2), encoding="utf-8")

    # Montee progressive (warm-up) du lr de l'encodeur des qu'il devient entrainable. Sans elle, le
    # premier essai DINOv3 (Kaggle) s'est effondre au degel : AUC val 0.85 -> 0.62, perte 1.07 -> 1.51.
    # Adam deplace chaque poids d'environ lr des les premiers pas, avec les gradients bruites d'un
    # decodeur encore jeune : assez pour brouiller les caracteristiques pre-entrainees.
    warm_total = (max(1, int(round(unfreeze_warmup * len(tr_dl))))
                  if (arch != "unet" and unfreeze_warmup > 0) else 0)
    warm_step = None                                           # None : montee pas encore commencee
    t0 = time.perf_counter()
    for ep in range(epochs):
        if arch != "unet" and ep == freeze_epochs:
            if freeze_epochs > 0:
                model.set_encoder_frozen(False)
            warm_step = 0 if warm_total else None
            print(f"   encoder trainable from epoch {ep + 1} (lr x{enc_lr_mult}"
                  f"{f', warm-up over {warm_total} steps' if warm_total else ''})", flush=True)
        enc_base = opt.param_groups[1]["lr"] if arch != "unet" else None   # valeur cosinus de l'epoque
        model.train()
        tot, n, tdata = 0.0, 0, 0.0
        tb = time.perf_counter()
        for bi, (x, y, m) in enumerate(tr_dl):
            tdata += time.perf_counter() - tb
            if warm_step is not None and warm_step < warm_total:
                warm_step += 1
                opt.param_groups[1]["lr"] = enc_base * warm_step / warm_total
            x, y, m = x.to(device), y.to(device), m.to(device)
            loss = _loss(model, x, y, m)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(y); n += len(y)
            if es_iter is not None and bi % 3 == 0:          # un lot EuroSAT tous les 3 lots GDD
                xe, ye, me = next(es_iter)
                xe, ye, me = xe.to(device), ye.to(device), me.to(device)
                le = _loss(model, xe, ye, me)
                opt.zero_grad(); le.backward(); opt.step()
                tot += le.item() * len(ye); n += len(ye)
            tb = time.perf_counter()
        head_lr = opt.param_groups[0]["lr"]
        if arch != "unet":
            enc_lr = opt.param_groups[1]["lr"]                 # lr effectif en fin d'epoque (apres montee)
            opt.param_groups[1]["lr"] = enc_base               # restaure avant le cosinus (formule recursive)
        sched.step()
        auc, iou, labels, scores = evaluate(model, va_dl, device)
        lr_txt = (f"lr {head_lr:.1e}" if arch == "unet" else
                  f"lr head {head_lr:.1e} enc {'frozen' if ep < freeze_epochs else f'{enc_lr:.1e}'}")
        # critere de choix : AUC seule (v1-v3) ou AUC + IoU du masque (v4 : detection ET localisation)
        crit = auc if select == "auc" else (auc + (0.0 if np.isnan(iou) else iou))
        es_auc = es_iou = float("nan")
        es_txt = ""
        if es_va_dl is not None:                               # v5 : les deux formats comptent autant
            es_auc, es_iou, es_labels, es_scores = evaluate(model, es_va_dl, device)
            crit += es_auc if select == "auc" else es_auc + (0.0 if np.isnan(es_iou) else es_iou)
            es_txt = f"  EuroSAT AUC {es_auc:.4f} IoU {es_iou:.3f}"
        dt = time.perf_counter() - t0
        history.append({"epoch": ep + 1, "loss": tot / n, "val_auc": auc, "val_iou": iou,
                        "eurosat_auc": es_auc, "eurosat_iou": es_iou, "val_score": crit, "seconds": dt})
        print(f"epoch {ep + 1:2d}/{epochs}  loss {tot / n:.4f}  val AUC {auc:.4f}  val IoU {iou:.3f}{es_txt}  "
              f"score {crit:.4f}  {lr_txt}  [{dt:.0f}s total, data wait {tdata:.0f}s]", flush=True)
        if not np.isnan(crit) and crit > best:
            best, best_epoch, best_state = crit, ep + 1, copy.deepcopy(model.state_dict())
            best_auc_at, best_iou_at = auc, iou
            if es_va_dl is not None:
                es_state.update(auc=es_auc, iou=es_iou,
                                threshold=float(np.quantile(es_scores[es_labels == AUTHENTIC], 0.95)))
            persist(best_state, best_epoch, auc, choose_threshold(labels, scores),
                    stopped_epoch, write_json=False)      # sauvegarde incrementale (anti-interruption)
            print(f"   -> best so far, checkpoint saved to {name}", flush=True)
        # arret anticipe (sur min_delta) : protege contre le sur-apprentissage cross-domain
        if not np.isnan(crit) and crit > best_for_stop + min_delta:
            best_for_stop, since_improve = crit, 0
        else:
            since_improve += 1
            if patience and since_improve >= patience:
                stopped_epoch = ep + 1
                print(f"early stopping at epoch {ep + 1}: no val {select} gain > {min_delta} "
                      f"for {patience} epochs (best epoch {best_epoch}, score {best:.4f})", flush=True)
                break
        # budget de temps (session cloud limitee) : on s'arrete AVANT la coupure, en gardant la marge
        # d'une epoque + l'evaluation finale.
        if time_budget_h and ep + 1 < epochs:
            per_epoch = dt / (ep + 1)
            if dt + 1.5 * per_epoch > time_budget_h * 3600:
                stopped_epoch = ep + 1
                print(f"time budget {time_budget_h} h reached after epoch {ep + 1} "
                      f"({dt / 3600:.2f} h used) -> stopping cleanly", flush=True)
                break

    model.load_state_dict(best_state)
    _, _, labels, scores = evaluate(model, va_dl, device)
    threshold = choose_threshold(labels, scores)
    es_txt = ""
    if es_va_dl is not None:
        _, _, el, esc = evaluate(model, es_va_dl, device)
        es_state["threshold"] = float(np.quantile(esc[el == AUTHENTIC], 0.95))
        es_txt = (f", EuroSAT val AUC {es_state['auc']:.4f} IoU {es_state['iou']:.3f} "
                  f"threshold {es_state['threshold']:.3f}")
    persist(best_state, best_epoch, best_auc_at, threshold, stopped_epoch, write_json=True)   # finale + run.json
    print(f"saved {out_dir / name}  (best epoch {best_epoch}, val AUC {best_auc_at:.4f}, "
          f"val IoU {best_iou_at:.3f}, threshold {threshold:.3f}{es_txt})", flush=True)
    return out_dir / name


def main():
    ap = argparse.ArgumentParser(description="Train the 3-class GDD detector")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--base", type=int, default=24)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no-eurosat", action="store_true", help="ne pas ajouter les reels EuroSAT")
    ap.add_argument("--no-aerial", action="store_true", help="ne pas ajouter les reels aeriens (WHU-RS19/RSSCN7)")
    ap.add_argument("--patience", type=int, default=0, help="arret anticipe : epoques sans gain val AUC (0 = off)")
    ap.add_argument("--min-delta", type=float, default=0.002, help="gain minimal du critere compte comme progres")
    # --- v4 ---
    ap.add_argument("--arch", choices=ARCHS, default="unet", help="unet (v1-v3) | effb0 | convnext_dinov3")
    ap.add_argument("--no-pretrained", action="store_true", help="encodeur sans poids pre-entraines (tests)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--freeze-epochs", type=int, default=0, help="epoques initiales encodeur gele")
    ap.add_argument("--enc-lr-mult", type=float, default=0.1, help="lr encodeur = lr x ce facteur")
    ap.add_argument("--rescale-p", type=float, default=0.0, help="proba changement d'echelle reel x0.5-x3")
    ap.add_argument("--select", choices=("auc", "auc+iou"), default="auc", help="critere du meilleur checkpoint")
    ap.add_argument("--time-budget-h", type=float, default=0.0, help="arret propre avant N heures (0 = off)")
    ap.add_argument("--out-dir", default=str(OUT))
    ap.add_argument("--out-name", default=None)
    ap.add_argument("--unfreeze-warmup", type=float, default=1.0,
                    help="epoques de montee lineaire du lr encodeur a partir du degel (0 = saut direct)")
    ap.add_argument("--eurosat-forgeries", action="store_true",
                    help="v5 : tuiles EuroSAT reelles ET falsifiees (train du jeu de phase 1) + validation EuroSAT")
    a = ap.parse_args()
    run(epochs=a.epochs, batch=a.batch, lr=a.lr, base=a.base, workers=a.workers, seed=a.seed,
        smoke=a.smoke, eurosat=not a.no_eurosat, aerial=not a.no_aerial,
        patience=a.patience, min_delta=a.min_delta, out_dir=a.out_dir, arch=a.arch,
        pretrained=not a.no_pretrained, freeze_epochs=a.freeze_epochs, enc_lr_mult=a.enc_lr_mult,
        rescale_p=a.rescale_p, select=a.select, time_budget_h=a.time_budget_h, out_name=a.out_name,
        unfreeze_warmup=a.unfreeze_warmup, eurosat_forgeries=a.eurosat_forgeries)


if __name__ == "__main__":
    main()
