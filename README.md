# Trust the Pixel

**Check where a satellite image comes from, and whether its pixels were edited or made by AI, before anyone acts on it.**

Team BitFlip · IEEE TSYP14 Technical Challenge, Track 3 · second place

![From the satellite to the analyst: ground station, receiver, analyst console](docs/images/story.png)

## The story

Scientists, farmers, rescue teams and armies act on satellite pictures. They do not check them. They believe the picture.

In 2019 the US military's imagery agency warned that an adversary could plant a fake bridge in satellite images. An army that trusts it sends its trucks to a bridge that does not exist. So the question is: **can we trust the pixel?**

Our answer follows one image to the analyst:

1. **The ground station signs it:** a SHA-256 fingerprint, an Ed25519 signature, an entry in a signing log.
2. **The receiver asks two questions.** *Layer 1:* is this the image the station sent? (22 checks, before any model runs.) *Layer 2:* do the pixels look edited? (An AI detector draws a mask of the change.)
3. **The analyst sees one verdict, with the reason.**

Then we attacked it ourselves, ten ways. A forger with the stolen key passes layer 1, so layer 2 finds the edit. We fooled our own AI with invisible noise, and the signing log raised the alarm 84 seconds later. Nine attacks were fully stopped, the request flood only partly.

It runs on one laptop, on CPU, with public data.

## Demo

**[Try the detector online](https://huggingface.co/spaces/yAissin/pixel-flip)** · **[Download the trained model](https://huggingface.co/yAissin/pixel-flip)**

![The security console during live traffic](docs/images/console.png)

| | |
|---|---|
| ![Inspector during an attack](docs/images/console-attack-s2.png) | **Forged image, valid signature.** The key was stolen and a block pasted in. Layer 1 passes; the detector marks the edit in red: `SUSPECTED`. |
| ![The ten attacks on the kill chain](docs/images/attacks-kill-chain.png) | **Ten attacks, run live.** Each is placed on the Cyber Kill Chain, with the step where it was stopped. |

Two-minute highlights: [`docs/demo/highlights.mp4`](docs/demo/highlights.mp4)

## What it does

Every product gets one verdict:

| Verdict | Meaning |
|---|---|
| `NOT_DETECTED` | Passed every check, no pixel evidence of an edit |
| `REVIEW` | Something is odd: an analyst should look |
| `SUSPECTED` | Valid signature, but the pixels show an edit (a mask marks it) |
| `REJECTED` | Failed a provenance check, refused before any pixel was read |
| `ALERT` | System event: a stolen key in use, or a tampered detector or configuration |

![What happens to one image](docs/figures/pipeline.png)

- **Provenance:** a signed manifest (SHA-256 and metadata, Ed25519) and 22 checks: format, signature, hash, metadata, replay.
- **Pixel forensics:** a model reads each image at its own size and draws the edit mask.
- **Cross-checks:** signing-log match (`KEY_COMPROMISE`), near-duplicate fingerprint, location check, pinned model and configuration.

## Results

Measured on the receiver virtual machine (1 vCPU, 3 GB RAM, CPU only).

| Metric | Result |
|---|---|
| Detection, large images | AUC 0.987 / 0.995 / 0.971 on images like the training ones / from generators never seen / from places never seen; edit-mask F1 0.65 |
| Detection, 64 px Sentinel-2 tiles | 99.4 % of splices and colour edits caught; copy-move 65 %, blur 24 % |
| False alarms | 0.7 % on 22,000 unseen Sentinel-2 tiles; 1.1 % on one night of live traffic (11 of 1,021 images) |
| Latency | 0.4 s for a 64 px tile, 3 s for 512 px, 10 s for about 1000 px |
| Memory | 479 MB after loading, 847 MB peak |
| Security overhead | 56 to 90 ms per product |
| Attacks | Ten scenarios: nine fully stopped, the request flood only partly |

Details: four PDFs in [`reports/`](reports), also merged in `TrustThePixel_Phase2_Report.pdf`.

## The detector in detail (layer 2)

![The layer-2 model](docs/images/model-architecture.png)

| | |
|---|---|
| Model | `EncUNet`, 32.3 M parameters, 123 MB (`src/models/enc_unet.py`) |
| Encoder | DINOv3 ConvNeXt-Tiny, pretrained on 1.7 billion web images |
| Decoder | U-Net, with skips from strides 16, 8, 4 and a full-resolution branch |
| Outputs | Edit mask (same size as the image) and image label (authentic / edited / AI-made) |
| Input | RGB, never resized: a 64 px image is read whole, anything else in 256 px tiles |
| Loss | Cross-entropy (label) + BCE and Dice (mask) |
| Training | AdamW; encoder frozen for 2 epochs, then fine-tuned at 1/100 of the learning rate; zoom, JPEG, noise and blur on every image. About 4 to 5 hours on a free Kaggle GPU (`src/gdd/train_gdd.py`) |
| Data | GDD training split (5,000 real, 5,000 AI-made, 1,410 edited), real and forged EuroSAT tiles, 3,805 real aerial images |
| Kept out of training | Object-splice edits, 3 generators, 3 image sources: used only for testing |
| Alarm levels | 0.30 for 64 px images, 0.93 for tiled images, set on validation data only (`lab/services/receiver/detector.json`) |

**Model history.** AUC on three GDD test sets (images like the training ones / generators never seen / places never seen); mask F1 on the edit types seen in training.

| Model | What changed | AUC | Mask F1 |
|---|---|---|---|
| v1 | small U-Net (1.1 M parameters), GDD only | 0.863 / 0.973 / 0.812 | n/a |
| v2 | + 5,000 real EuroSAT tiles | 0.858 / 0.982 / 0.845 | n/a |
| v3 | + 3,805 real aerial images | 0.874 / 0.982 / 0.884 | 0.18 |
| v4a | EfficientNet-B0 encoder (6 M) + zoom augmentation | 0.932 / 0.975 / 0.868 | 0.44 |
| v4b | DINOv3 ConvNeXt-Tiny encoder (32 M) + zoom augmentation | 0.970 / 0.988 / 0.941 | 0.59 |
| **v5 (final)** | + 3,000 forged EuroSAT tiles | **0.987 / 0.995 / 0.971** | **0.64** |

v1 to v4 had only seen real EuroSAT tiles and scored 0.50 to 0.60 on forged ones; v5 reaches 0.82.

**Detection by edit type** (500 edited test images, at the alarm level):

| Edit | Caught | | Edit | Caught |
|---|---|---|---|---|
| Splice (block from another image) | 100 % | | Object copy-move (small object copied inside the image) | **36 %** |
| Object splice (held out of training) | 78 % | | Simple copy-move | 87 % |
| Inpainting (repainted area) | 76 % | | Fully regenerated image | 88 % |

AI-made images: 86.8 % caught from generators seen in training, 81.2 % from generators never seen.

## Set it up

A small lab of three virtual machines: a ground station, a receiver with the console, and a Kali attacker ([`lab/README.md`](lab/README.md)).

**You need**
- Windows 11, VirtualBox 7.2, Vagrant 2.4+, Git Bash, Python 3.13. 35 GB of disk, 8 GB of RAM, plus 4 GB left free for Windows.
- The GDD test images and the model weights (steps 2 and 3).
- On another system, change the `V=` line at the top of the scripts in `lab/scenarios/` (they call Vagrant at `C:\Program Files\Vagrant`).

**Steps**

1. **Code and packages.**
   ```bash
   git clone https://github.com/Yassin-ayedi/Pixel-Flip.git && cd Pixel-Flip
   python -m pip install -r requirements.txt -r requirements-extra.txt
   ```

2. **Images.** Download GDD (Hugging Face `geodf/gdd`) into `data/raw/gdd/`, keeping its layout. The lab only uses the `test/` files listed in `lab/services/ground/feed_images.txt` (about 1,000 images).
   ```bash
   hf download geodf/gdd --repo-type dataset --include "test/*" --local-dir data/raw/gdd
   ```

3. **Weights.** Put `gdd_convnext_dinov3_v5.pt` in `outputs/gdd/`. They are not in this repo: copy yours, or [train them](#train-the-model-yourself).

4. **Create the machines** (30 to 45 minutes the first time):
   ```bash
   cd lab && vagrant up
   ```

5. **Start the ground station:**
   ```bash
   vagrant ssh eo-ground -c "cd /opt/ttp/lab/services/ground && docker compose up -d --build"
   ```

6. **Enrol the station's key, install the receiver and the console** (the receiver takes 2 minutes to load the model):
   ```bash
   cd .. && python lab/scripts/enroll_key.py
   cd lab
   vagrant ssh eo-receiver -c "sudo bash /opt/ttp/lab/services/receiver/deploy.sh"
   vagrant ssh eo-receiver -c "sudo bash /opt/ttp/lab/services/dashboard/deploy.sh"
   ```

7. **Open the console:** `http://192.168.56.20:8000`

8. **Attack it** (all ten scenarios take 30 to 45 minutes):
   ```bash
   bash scenarios/run_all_tests.sh
   ```
   Clean console for a new demo: `bash scripts/reset_receiver_history.sh`. Stop: `vagrant halt`. Remove: `vagrant destroy -f`.

Boot problems or low memory: see [`lab/README.md`](lab/README.md).

## Train the model yourself

The notebook downloads GDD's training images and the encoder itself. You prepare the rest once:

1. **EuroSAT tiles.** Unzip EuroSAT into `data/raw/eurosat/EuroSAT_RGB/`, then build the forged set:
   ```bash
   python -m src.preprocessing.build_tampered_eurosat --n_sources 5000   # writes data/processed/eurosat_tampered.npz
   ```
2. **Aerial images.** `pip install datasets`, then run this from the repository root:
   ```python
   from pathlib import Path
   from datasets import load_dataset
   for repo, name in [("jonathan-roberts1/WHU-RS19", "whurs19"), ("jonathan-roberts1/RSSCN7", "rsscn7")]:
       out = Path("data/raw/aerial_reals") / name
       out.mkdir(parents=True, exist_ok=True)
       for i, row in enumerate(load_dataset(repo, split="train")):
           row["image"].convert("RGB").save(out / f"{i:05d}.jpg", quality=95)
   ```
3. **Kaggle.** Upload a private dataset holding the `whurs19/` and `rsscn7/` folders and `eurosat_tampered.npz`.
4. **Run** [`notebooks/kaggle_train_v5.ipynb`](notebooks/kaggle_train_v5.ipynb) with that dataset attached, GPU and internet on, and a `HF_TOKEN` secret that has access to DINOv3 and GDD. About 4 to 5 hours.

A new run will not match the published numbers exactly.

## The ten attack scenarios

| Scenario | Attack | Expected result |
|---|---|---|
| S1 | A mirror swaps the image in transit | `REJECTED` (`HASH_MISMATCH`) |
| S2 | Image edited and signed with a stolen key | `SUSPECTED` by the detector |
| S2+ | The same forgery, laundered; the key is then revoked | `KEY_COMPROMISE`, then `KEY_REVOKED` |
| S3 | An old real image sent again | `REJECTED` (replay) or `REVIEW` (near-duplicate) |
| S4 | The detector swapped for a blind one | the receiver halts (`DETECTOR_INTEGRITY`) |
| S5 | Decompression bomb, corrupt and disguised files | `REJECTED`, the receiver keeps running |
| S6 | A real image with a false location | `REVIEW` (`GEO_IMPLAUSIBLE`) |
| S7 | A request flood on the product server | throttled (HTTP 429), partly absorbed |
| S8 | Invisible noise that fools the detector | `NOT_DETECTED`, then `KEY_COMPROMISE` |
| S9 | An insider edits the trusted-key list | the receiver halts (`CONFIG_TAMPERED`) |

Scripts: `lab/scenarios/`, one folder per scenario.

## Use the checks without the lab

```bash
# check one signed image with both layers
python -m src.pipeline.analyze --image <image> --manifest <image_id>.manifest.json \
  --config-dir <folder with trusted_keys.json, policy.json, ledger.json> \
  --model outputs/gdd/gdd_convnext_dinov3_v5.pt --detector-config lab/services/receiver/detector.json \
  --out <report folder>

# provenance test cases: 13 attack scenes, 35 edge cases, 5 invariants
cd src/security && python run_security_cases.py
```

Layer-1 guide: [`src/security/README.md`](src/security/README.md).

## Repository layout

```
src/
  security/      layer 1: the 22 checks, signing-log reconciliation, near-duplicate index, location check, tests
  gdd/           training, evaluation and calibration of the layer-2 model
  models/        the layer-2 model and an earlier small U-Net
  pipeline/      detector.py (native-size reading), analyze.py (both layers and the verdict)
  forensics/     noise residuals, error-level analysis, laundering operations
  preprocessing/ tampered Sentinel-2 dataset builder
lab/             the three virtual machines and the ten attacks
reports/         the four reports, as PDF
docs/            images and the demo video of this README
notebooks/       Kaggle notebooks that train the layer-2 model
tests/           pytest suite
```

`data/`, `models/` and `outputs/` are not versioned.

## Limits

* The detector alone can be fooled: invisible noise took a forgery's score from 1.00 to 0.00. The signing log still caught it.
* False alarms depend on the imagery: 42 % on DOTA aerial images, about 5 % on Million-AID, 0 to 2 % in the lab.
* Small objects copied inside an image are caught only 36 % of the time; on 64 px tiles, copy-moves 65 % and blurs 24 %.
* A fully compromised ground station, signing log included, defeats the log check.
* Keys are software keys; a real deployment would use an HSM or TPM.

## Data, encoder and licences

Everything is downloaded separately.

| What | Get it from | Licence | Used for |
|---|---|---|---|
| Encoder: DINOv3 ConvNeXt-Tiny | [Hugging Face](https://huggingface.co/facebook/dinov3-convnext-tiny-pretrain-lvd1689m) (accept Meta's terms) | [DINOv3 licence](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md) | Pretrained start |
| GDD | [Hugging Face](https://huggingface.co/datasets/geodf/gdd) (accept the terms) | CC-BY-4.0; source images keep their own | Training, testing, lab feed |
| EuroSAT RGB | [Zenodo 7711810](https://zenodo.org/records/7711810) | MIT | 64 px tiles |
| WHU-RS19 (1,005 images) | [Hugging Face copy](https://huggingface.co/datasets/jonathan-roberts1/WHU-RS19), [original page](https://captain-whu.github.io/BED4RS) | unclear | Extra real images |
| RSSCN7 (2,800 images) | [Hugging Face copy](https://huggingface.co/datasets/jonathan-roberts1/RSSCN7), [original page](https://github.com/palewithout/RSSCN7) | research and academic use | Extra real images |

GDD already contains the sources below, so there is nothing more to download. Their original pages:

| Source | Licence | Used in GDD for |
|---|---|---|
| [fMoW](https://github.com/fMoW/dataset) | fMoW Challenge Public License | training places |
| [Million-AID](https://captain-whu.github.io/DiRS) | see its page | training places |
| [xBD](https://www.xview2.org) | CC BY-NC-SA (non-commercial) | training places |
| [DOTA](https://captain-whu.github.io/DOTA/) | academic use only | test-only places |
| [INRIA Aerial Image Labeling](https://project.inria.fr/aerialimagelabeling/) | see its page | test-only places |
| [ORBITaL-Net](https://plus.figshare.com/articles/dataset/ORBITaL-Net_Training_Library_for_Building_Extraction/25282225) | see its page | test-only places |

Because of the training data, use a trained model for research and non-commercial work only. The DINOv3 licence also excludes military use. Test crops made from xBD are not in this repo; `python -m src.security.generate_vhr_scenes` rebuilds them.

## Credits

EuroSAT (Helber et al., 2019), GDD (Arndt et al., 2026), DINOv3 (Meta, 2025). ConvNeXt, U-Net and EfficientNet are cited in report 2.
