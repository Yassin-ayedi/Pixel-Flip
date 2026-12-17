# Trust the Pixel

**Check where a satellite image comes from, and whether its pixels were edited or made by AI, before anyone acts on it.**

Team BitFlip · IEEE TSYP14 Technical Challenge, Track 3 (*Ground Truth Under Attack*) · second place

![From the satellite to the analyst: ground station, receiver, analyst console](docs/images/story.png)

## The story

Right now a satellite is passing overhead, photographing the planet. Climate scientists watch floods and fires in its pictures. Farmers and food agencies read crop health from them. Rescue teams choose which road to take after a hurricane. Armies decide where to send their soldiers. All of them have one thing in common: they do not go there to check. They believe the picture.

In 2019 the US military's imagery agency warned that an adversary could plant a fake bridge in satellite images. An army that trusts that picture sends its trucks to a bridge that does not exist. So the question is not only *what did the satellite see*, but **can we trust the pixel?**

Our answer follows one image on its way to the analyst:

1. **The ground station signs it.** It fingerprints the pixels (SHA-256: change one pixel and the hash changes), signs the fingerprint with its own secret key (Ed25519) and writes it in a signing log.
2. **The receiver asks two questions.** *Layer 1:* is this the image the station sent? Twenty-two checks on the file, the signature, the history and the place, before any model looks at it. *Layer 2:* do the pixels look edited? An AI detector reads the image itself and draws a mask of what it thinks was changed.
3. **The analyst sees one verdict, with the reason**: the image, the mask, and why.

Then we attacked it ourselves, ten ways, from a Kali Linux machine, and recorded each attack. A forger who stole the station's key passes layer 1, so layer 2 finds the pasted block. We even fooled our own AI with invisible noise, and the signing log raised the alarm 84 seconds later. No single defence caught every attack; together, nine of the ten were fully stopped, and the tenth (a request flood) only partly.

Everything runs on one laptop, on CPU, with public data and no special hardware.

## Demo

![The security console during live traffic](docs/images/console.png)

| | |
|---|---|
| ![Inspector during an attack](docs/images/console-attack-s2.png) | **A forged image with a valid signature.** An attacker stole the station's signing key and pasted a block into a real image. The signature passes, so the pixel detector takes over: the product is `SUSPECTED` and the edit is marked in red. |
| ![The ten attacks on the kill chain](docs/images/attacks-kill-chain.png) | **Ten attacks, run live against our own system.** Each one is placed on the Cyber Kill Chain, with the step where the system stopped it. Nine were fully stopped; the request flood only partly. |

Watch the two-minute highlights: [`docs/demo/highlights.mp4`](docs/demo/highlights.mp4) (the stolen-key forgery, and the attack that fools the AI but not the signing log).

## What it does

Every product gets one verdict:

| Verdict | Meaning |
|---|---|
| `NOT_DETECTED` | The product passed every check, and no pixel evidence of an edit was found |
| `REVIEW` | Something is odd (weak pixel evidence, a near-duplicate of an older image, an implausible location): an analyst should look |
| `SUSPECTED` | The signature is valid, but the pixels show an edit; a mask marks the edited area |
| `REJECTED` | The product failed a provenance check and was refused before any pixel was read |
| `ALERT` | A system-level event, such as a signing key used where it should not be, or a tampered detector or configuration |

Three mechanisms work together:

1. **Provenance.** The sender signs a manifest that holds the image's SHA-256 hash and its metadata (Ed25519). The receiver runs 22 checks in a fixed order: format, signature, hash, metadata, replay.
2. **Pixel forensics.** A signature cannot see an edit made *before* signing. An image-forensics model (a DINOv3 ConvNeXt-Tiny encoder with a U-Net decoder) scores the pixels and draws a mask of the edited area. It reads each image at its own resolution and never shrinks it.
3. **Cross-checks.** Each accepted product is matched against the sender's signing log, so a stolen key shows up as `KEY_COMPROMISE`. A fingerprint catches old images sent again, the claimed location is checked, and the receiver pins its own model and configuration, so a tampered receiver stops instead of failing silently.

![What happens to one image](docs/figures/pipeline.png)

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

The details are in four PDFs in [`reports/`](reports), also merged in `TrustThePixel_Phase2_Report.pdf`: overview, data and models, security assessment (threat model, Cyber Kill Chain, MITRE ATT&CK and ATLAS, 15 rated findings), and system and lab.

## The detector in detail (layer 2)

![The layer-2 model](docs/images/model-architecture.png)

**Architecture** (`src/models/enc_unet.py`, `EncUNet`, 32.3 M parameters, 123 MB). The encoder is a **pretrained DINOv3 ConvNeXt-Tiny**, trained on 1.7 billion web images before it ever saw a satellite, (4 stages, strides 4 to 32, 96 to 768 channels). The decoder is a **U-Net**: bilinear upsampling from stride 32 back to 1, with a skip connection and two 3×3 conv-BN-ReLU blocks at each stage. Strides 16, 8 and 4 take their skip from the encoder; stride 1 takes it from a small full-resolution convolutional branch on the input, because generation traces live in the finest detail. A 1×1 convolution gives the **edit mask** at the image's own size. The **image label** (authentic / edited / AI-made) comes from an MLP over the concatenation of the stage-4 mean and max pooling (2 × 768 values) and the max and mean of the mask logits, so the class decision also sees the mask. Input is RGB only: an earlier 7-channel variant (RGB + 3 SRM noise residuals + ELA) scored lower (AUC 0.92 against 0.96) and is kept in `src/models/forensic_unet.py` for comparison.

**Training** (`src/gdd/train_gdd.py`, `notebooks/kaggle_train_v5.ipynb`). The loss is cross-entropy on the label, plus binary cross-entropy on the mask for authentic and edited images, plus Dice on the mask for edited images. AdamW (weight decay 1e-4), learning rate 1e-3 for the decoder and heads, cosine schedule, batch 16, 256 px crops. The encoder is frozen for 2 epochs, then unfrozen at 1/100 of the learning rate after a one-epoch linear warm-up (without the warm-up, training collapsed at the unfreeze). Every training image, real or fake, gets a random zoom of ×0.5 to ×3 with probability 0.5 (so that resampling smoothness cannot mean "fake") and random JPEG compression, resize, noise and blur. Model selection uses validation AUC and mask IoU on GDD and EuroSAT together; early stopping with patience 6 (stopped at epoch 24, best epoch 18). About 4 to 5 hours on a free Kaggle GPU. Seed 0.

**Data.** GDD training split (5,000 real, 5,000 AI-made, 1,410 edited with masks), 5,000 real EuroSAT tiles, 3,805 real aerial images, and 3,000 forged EuroSAT tiles with masks. Held out of training and used only for testing: the edit type *object splice*, three image generators (RSPaint, SD3.5 Medium, GeoSynth), and three image sources (OrbitalNet, DOTA, INRIA).

**Inference** (`src/pipeline/detector.py`). Images are never resized. A 64 × 64 image is read whole and scored `1 - P(authentic)` (review 0.25, alarm 0.30). Any other size is cut into 256 px tiles on a grid (the last row and column move back to end at the edge), the tile masks are stitched, and the image score is `max(mean over tiles of P(AI-made), max over tiles of P(edited))` (review 0.66, alarm 0.93). The thresholds are quantiles of real validation images (5 % and 2 % false-alarm levels), never tuned on test data; they live in `lab/services/receiver/detector.json` and are recalculated by `src/pipeline/calibrate_detector.py`.

**Model history.** Each step changed one thing. AUC is on three GDD test sets: images like the training ones, generators never seen, places never seen. Mask F1 is the pixel F1 at 0.5 on the edit types seen in training.

| Model | What changed | AUC (same / new generators / new places) | Mask F1 |
|---|---|---|---|
| v1 | small U-Net (1.1 M parameters), GDD only | 0.863 / 0.973 / 0.812 | n/a |
| v2 | + 5,000 real EuroSAT tiles | 0.858 / 0.982 / 0.845 | n/a |
| v3 | + 3,805 real aerial images | 0.874 / 0.982 / 0.884 | 0.18 |
| v4a | EfficientNet-B0 encoder (6 M) + zoom augmentation | 0.932 / 0.975 / 0.868 | 0.44 |
| v4b | DINOv3 ConvNeXt-Tiny encoder (32 M) + zoom augmentation | 0.970 / 0.988 / 0.941 | 0.59 |
| **v5 (final)** | + 3,000 forged EuroSAT tiles | **0.987 / 0.995 / 0.971** | **0.64** |

v1 to v4 had only seen *real* EuroSAT tiles and learned "a small Sentinel-2 tile is real": their AUC on forged EuroSAT tiles was 0.50 to 0.60. Adding forged tiles in v5 brings it to 0.82 (the original small Phase 1 model, trained only on EuroSAT, reaches 0.90 there), while v5 is also the best on every large-image test set.

**Detection by edit type** (500 edited test images, receiver alarm level; real images flagged: 2.3 % on places like the training ones):

| Edit | Caught | | Edit | Caught |
|---|---|---|---|---|
| Splice (block from another image) | 100 % | | Object copy-move (small object copied inside the image) | **36 %** |
| Object splice (held out of training) | 78 % | | Simple copy-move | 87 % |
| Inpainting (repainted area) | 76 % | | Fully regenerated image | 88 % |

AI-made images: 86.8 % caught from the generators seen in training, 81.2 % from generators never seen. Overall, 77.6 % of the edited images reach the alarm level and 82.6 % reach review or alarm.

## Set it up

The system is a small lab of three virtual machines (a ground station, a receiver with the console, and a Kali attacker), described in [`lab/README.md`](lab/README.md).

**You need**
- A Windows 11 PC with VirtualBox 7.2, Vagrant 2.4 or later, Git for Windows (Git Bash) and Python 3.13. About 35 GB of free disk and 8 GB of RAM for the machines, plus 4 GB left free for Windows. The scenario scripts call Vagrant at `C:\Program Files\Vagrant`; on another system, change the `V=` line at the top of the scripts in `lab/scenarios/`.
- The layer-2 model weights (step 3). They are not in this repository.
- The GDD test images the ground station sends (step 2).

**Steps**

1. **Get the code and the Python packages.**
   ```bash
   git clone https://github.com/Yassin-ayedi/Pixel-Flip.git && cd Pixel-Flip
   python -m pip install -r requirements.txt -r requirements-extra.txt
   python -m pytest -q                        # optional: unit tests, 1-2 minutes
   ```

2. **Download the images.** The ground station sends test images from the Geospatial Deepfakes Dataset (GDD, Hugging Face `geodf/gdd`). Put them in `data/raw/gdd/`, keeping the folder layout: the files the lab uses are listed in `lab/services/ground/feed_images.txt` (only the `test/` part is needed, about 1,000 images). EuroSAT RGB ([Zenodo](https://zenodo.org/records/7711810)) is only needed for the 64 px tests and for training.

3. **Get the model weights**, and place the file at `outputs/gdd/gdd_convnext_dinov3_v5.pt`.
   - **If you saved them:** just copy the file there. This is the easy way, so keep it somewhere safe.
   - **Otherwise train them** on a free Kaggle GPU (4 to 5 hours) with [`notebooks/kaggle_train_v5.ipynb`](notebooks/kaggle_train_v5.ipynb). It needs a Hugging Face token with access to Meta's DINOv3 weights, and the notebook's header lists the extra data to attach. The weights cannot be published here because of the DINOv3 licence.

4. **Create the three machines** (the first time it downloads the boxes and takes 30 to 45 minutes):
   ```bash
   cd lab && vagrant up
   ```

5. **Start the ground station** (the producer sends one image every 30 s, and the signer signs it):
   ```bash
   vagrant ssh eo-ground -c "cd /opt/ttp/lab/services/ground && docker compose up -d --build"
   ```

6. **Enrol the station's public key on the receiver**, then **install the receiver and the console**:
   ```bash
   cd .. && python lab/scripts/enroll_key.py
   cd lab
   vagrant ssh eo-receiver -c "sudo bash /opt/ttp/lab/services/receiver/deploy.sh"
   vagrant ssh eo-receiver -c "sudo bash /opt/ttp/lab/services/dashboard/deploy.sh"
   ```
   The receiver needs about 2 minutes to load the model.

7. **Open the console** at `http://192.168.56.20:8000`. Products arrive and get their verdicts as they are analysed.

8. **Attack it.** Run one scenario from the table below, or all of them (30 to 45 minutes):
   ```bash
   bash scenarios/run_all_tests.sh
   ```
   To start the next demo with a clean console: `bash scripts/reset_receiver_history.sh`. To stop everything: `vagrant halt`. To remove the machines: `vagrant destroy -f`.

If a machine hangs at boot or the PC runs out of memory, see the notes in [`lab/README.md`](lab/README.md).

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

The scripts are in `lab/scenarios/`, one folder per scenario.

## Use the checks without the lab

**Check one signed image** with both layers:

```bash
python -m src.pipeline.analyze --image <image> --manifest <image_id>.manifest.json \
  --config-dir <folder with trusted_keys.json, policy.json, ledger.json> \
  --model outputs/gdd/gdd_convnext_dinov3_v5.pt --detector-config lab/services/receiver/detector.json \
  --out <report folder>
```

You get the verdict, the reason codes, a mask of the edited area and an HTML report.

**Run the provenance checks on their test cases** (13 attack scenes, 35 edge cases, 5 invariants):

```bash
cd src/security && python run_security_cases.py
```

The layer-1 module has its own guide: [`src/security/README.md`](src/security/README.md).

## Repository layout

```
src/
  security/      layer 1: the 22 checks, signing-log reconciliation, near-duplicate index, location check,
                 model integrity, test cases and runner, beginner web guide
  gdd/           training, evaluation and calibration of the layer-2 model
  models/        the layer-2 model (pretrained encoder + U-Net decoder) and an earlier small U-Net
  pipeline/      detector.py (reads an image at native size), analyze.py (both layers and the verdict)
  forensics/     noise residuals, error-level analysis, image-laundering operations
  preprocessing/ builds a tampered Sentinel-2 dataset (splice, copy-move, colour shift, blur, with exact masks)
lab/             the three virtual machines, the ground station, the receiver and console, the ten attacks
reports/         the four reports, as PDF
docs/            images and the demo video used in this README
notebooks/       Kaggle notebooks that train the layer-2 model
tests/           pytest suite
```

`data/`, `models/` and `outputs/` are not versioned.

## Limits

* The detector alone can be fooled: invisible adversarial noise took a forgery's score from 1.00 to 0.00. The chain still caught it through the signing log, which is why the other layers exist.
* False alarms depend on the imagery: 42 % on DOTA aerial images, about 5 % on Million-AID, 0 to 2 % on the images used in the lab.
* On 64 px tiles, copy-moves (65 %) and blurs (24 %) are often missed; small objects copied inside the same image are caught only 36 % of the time.
* If the sender's station is fully compromised, including its signing log, the log check no longer helps.
* The lab runs on 1-vCPU machines, so a request flood only partly saturates it.
* Signing keys are software keys. A real deployment would keep them in an HSM or TPM.

## Data and licences

Public data, downloaded separately: [EuroSAT RGB](https://zenodo.org/records/7711810) (MIT), the Geospatial Deepfakes Dataset GDD (CC-BY-4.0) with its xBD, fMoW, Million-AID, DOTA, INRIA and OrbitalNet images, and the WHU-RS19 and RSSCN7 aerial images. The xBD images are CC BY-NC-SA, so the test crops made from them are not included; `python -m src.security.generate_vhr_scenes` rebuilds them. The model builds on Meta's DINOv3, whose weights are not redistributed here.

## Credits

EuroSAT (Helber et al., 2019), built from Copernicus Sentinel-2 data. GDD (Arndt et al., 2026). DINOv3 (Meta, 2025). ConvNeXt, U-Net and EfficientNet are cited in report 2.
