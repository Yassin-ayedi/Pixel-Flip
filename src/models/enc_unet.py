"""UNet a encodeur PRE-ENTRAINE (v4b) : meme contrat que ForensicUNet.

    EncUNet(encoder="effb0")            EfficientNet-B0, ImageNet-1k (torchvision)
    EncUNet(encoder="convnext_dinov3")  ConvNeXt-Tiny DINOv3, LVD-1689M (transformers, poids sous licence
                                         DINOv3, depot Hugging Face a acces controle)

Pourquoi : le UNet v1-v3 (1,1 M parametres, poids aleatoires) apprend le raccourci le plus simple
de GDD (le reechantillonnage). Un encodeur pre-entraine sur des millions d'images part de
caracteristiques generales ; l'article GDD (arXiv 2611.31487) montre que des caracteristiques
DINOv3 se generalisent bien mieux aux sources reelles inconnues.

Contrat identique a ForensicUNet (aucune modification du pipeline) :
  * entree (N, 3, H, W) normalisee (x - 0.5) / 0.25 comme partout dans le projet ; le modele la
    reconvertit lui-meme vers la normalisation ImageNet attendue par l'encodeur ;
  * sortie (logits 3 classes (N, 3), logits masque (N, 1, H, W)) ; manip_score = 1 - P(authentique).
Ajouts : branche pleine resolution (detail pixel que l'encodeur sous-echantillonne des la premiere
couche), tete de classe MLP 2 couches, gel / degel de l'encodeur pour l'ajustement fin.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DINOV3_CNXT_TINY = "facebook/dinov3-convnext-tiny-pretrain-lvd1689m"
ENCODERS = ("effb0", "convnext_dinov3")
#: Copies locales des poids pre-entraines (dossier /models/ ignore par git : 111 Mo + licence DINOv3
#: qui ne permet pas de les republier librement). Si elles existent, elles sont utilisees : plus besoin
#: du compte Hugging Face ni d'Internet pour re-entrainer. Sinon (ex. Kaggle) : telechargement.
LOCAL_PRETRAINED = "models/pretrained"
LOCAL_DINOV3 = f"{LOCAL_PRETRAINED}/dinov3-convnext-tiny-pretrain-lvd1689m"
LOCAL_EFFB0 = f"{LOCAL_PRETRAINED}/efficientnet_b0_rwightman-7f5810bc.pth"


def _block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
    )


class _EffB0(nn.Module):
    """EfficientNet-B0 -> caracteristiques aux pas /2 /4 /8 /16 /32 (16, 24, 40, 112, 320 canaux)."""
    channels = {2: 16, 4: 24, 8: 40, 16: 112, 32: 320}

    def __init__(self, pretrained: bool):
        super().__init__()
        import os
        import torchvision
        if pretrained and os.path.isfile(LOCAL_EFFB0):                 # copie locale : pas de telechargement
            net = torchvision.models.efficientnet_b0(weights=None)
            net.load_state_dict(torch.load(LOCAL_EFFB0, map_location="cpu"))
        else:
            w = torchvision.models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
            net = torchvision.models.efficientnet_b0(weights=w)
        f = net.features
        self.s2, self.s4, self.s8 = nn.Sequential(f[0], f[1]), f[2], f[3]
        self.s16, self.s32 = nn.Sequential(f[4], f[5]), nn.Sequential(f[6], f[7])
        # f[8] (conv 1x1 vers 1280 canaux) n'est pas utilise : inutile pour un UNet, et couteux.

    def forward(self, x):
        e2 = self.s2(x); e4 = self.s4(e2); e8 = self.s8(e4); e16 = self.s16(e8); e32 = self.s32(e16)
        return {2: e2, 4: e4, 8: e8, 16: e16, 32: e32}


class _DINOv3ConvNeXt(nn.Module):
    """ConvNeXt DINOv3 (transformers) -> pas /4 /8 /16 /32. Sans pre-entrainement : meme architecture
    reconstruite depuis la configuration (sert a recharger un checkpoint sans rien telecharger)."""

    def __init__(self, pretrained: bool, enc_config: Optional[dict] = None, repo: str = DINOV3_CNXT_TINY):
        super().__init__()
        from transformers import DINOv3ConvNextConfig, DINOv3ConvNextModel
        if pretrained:
            import os
            if os.path.isfile(os.path.join(LOCAL_DINOV3, "model.safetensors")):   # copie locale
                self.net = DINOv3ConvNextModel.from_pretrained(LOCAL_DINOV3)
            else:
                self.net = DINOv3ConvNextModel.from_pretrained(repo, token=os.environ.get("HF_TOKEN"))
        else:
            cfg = DINOv3ConvNextConfig.from_dict(enc_config) if enc_config else DINOv3ConvNextConfig()
            self.net = DINOv3ConvNextModel(cfg)
        hs = self.net.config.hidden_sizes
        self.channels = {4: hs[0], 8: hs[1], 16: hs[2], 32: hs[3]}

    def forward(self, x):
        h = self.net(pixel_values=x, output_hidden_states=True).hidden_states   # [entree, /4, /8, /16, /32]
        return {4: h[1], 8: h[2], 16: h[3], 32: h[4]}


class EncUNet(nn.Module):
    """UNet 3 classes + masque, encodeur pre-entraine. Meme interface que ForensicUNet."""

    def __init__(self, encoder: str = "effb0", pretrained: bool = True, n_classes: int = 3,
                 enc_config: Optional[dict] = None, dropout: float = 0.2):
        super().__init__()
        if encoder not in ENCODERS:
            raise ValueError(f"encodeur inconnu {encoder!r} (choix : {ENCODERS})")
        self.encoder_name = encoder
        self.in_channels = 3
        self.n_classes = n_classes
        self.encoder = _EffB0(pretrained) if encoder == "effb0" else _DINOv3ConvNeXt(pretrained, enc_config)
        ch = self.encoder.channels
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        # Branche pleine resolution : les traces de generation sont dans le detail le plus fin.
        self.full = _block(3, 16)
        # Decodeur : /32 -> /16 -> /8 -> /4 -> /2 -> /1, concatenation des sauts disponibles.
        dec = {16: 256, 8: 128, 4: 64, 2: 32, 1: 16}
        self.dec_strides = (16, 8, 4, 2, 1)
        self.decs = nn.ModuleDict()
        cin = ch[32]
        for s in self.dec_strides:
            skip = 16 if s == 1 else ch.get(s, 0)
            self.decs[str(s)] = _block(cin + skip, dec[s])
            cin = dec[s]
        self.mask_out = nn.Conv2d(16, 1, 1)
        self.cls = nn.Sequential(nn.Linear(2 * ch[32] + 2, 256), nn.ReLU(inplace=True),
                                 nn.Dropout(dropout), nn.Linear(256, n_classes))
        self._encoder_frozen = False

    # ---- gel / degel de l'encodeur ------------------------------------------------------------
    def encoder_parameters(self):
        return self.encoder.parameters()

    def head_parameters(self):
        enc = {id(p) for p in self.encoder.parameters()}
        return [p for p in self.parameters() if id(p) not in enc]

    def set_encoder_frozen(self, frozen: bool) -> None:
        """Gele (frozen=True) : pas de gradient, et BatchNorm de l'encodeur en mode evaluation
        (ses statistiques pre-entrainees ne bougent pas)."""
        self._encoder_frozen = frozen
        for p in self.encoder.parameters():
            p.requires_grad_(not frozen)
        if frozen:
            self.encoder.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if self._encoder_frozen:
            self.encoder.eval()
        return self

    # ---- passe avant --------------------------------------------------------------------------
    def forward(self, x: torch.Tensor):
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError(f"Entree attendue (N, 3, H, W), recu {tuple(x.shape)}")
        h, w = x.shape[-2:]
        m = 32
        ph, pw = (-h) % m, (-w) % m                      # pas /32 : H et W completes a un multiple de 32
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="reflect")
        x01 = x * 0.25 + 0.5                             # (x-0.5)/0.25 -> [0,1]
        xn = (x01 - self.mean) / self.std                # -> normalisation ImageNet
        feats = self.encoder(xn)
        d = feats[32]
        for s in self.dec_strides:
            size = (x.shape[-2] // s, x.shape[-1] // s)
            d = F.interpolate(d, size=size, mode="bilinear", align_corners=False)
            skip = self.full(xn) if s == 1 else feats.get(s)
            d = self.decs[str(s)](d if skip is None else torch.cat([d, skip], 1))
        mask_logits = self.mask_out(d)[..., :h, :w]
        flat = mask_logits.flatten(1)
        e32 = feats[32]
        z = torch.cat([e32.mean((2, 3)), e32.amax((2, 3)),
                       flat.amax(1, keepdim=True), flat.mean(1, keepdim=True)], 1)
        return self.cls(z), mask_logits

    def manip_score(self, cls_logits: torch.Tensor) -> torch.Tensor:
        """Score 'manipulee' dans [0,1] = 1 - P(authentique)."""
        return 1.0 - torch.softmax(cls_logits, dim=1)[:, 0]

    def arch(self) -> dict:
        """Description enregistree dans le checkpoint (reconstruction sans telechargement)."""
        cfg = self.encoder.net.config.to_dict() if self.encoder_name == "convnext_dinov3" else None
        return {"type": "enc_unet", "encoder": self.encoder_name, "enc_config": cfg}


def build_from_checkpoint(ck: dict) -> nn.Module:
    """Reconstruit le detecteur d'un checkpoint (UNet v1-v3 ou EncUNet v4b) SANS telecharger de poids."""
    arch = ck.get("arch") or {}
    if arch.get("type") == "enc_unet":
        model = EncUNet(arch["encoder"], pretrained=False, n_classes=ck["n_classes"],
                        enc_config=arch.get("enc_config"))
    else:
        from src.models.forensic_unet import ForensicUNet
        model = ForensicUNet(in_channels=ck["in_channels"], base=ck["base"], n_classes=ck["n_classes"])
    model.load_state_dict(ck["state_dict"])
    return model
