# Earth-observation security lab (3 VMs)

A small, isolated copy of an Earth-observation image chain, so attacks run from a separate attacker machine against real network services and our two-layer defence reacts on its own machine.

```
          lab network "eo-lab" 192.168.56.0/24 (VirtualBox host-only)
 ┌───────────────────────────┐  ┌───────────────────────────┐  ┌──────────────────────┐
 │ eo-ground   .56.10         │  │ eo-receiver   .56.20       │  │ eo-attacker  .56.66   │
 │ Ubuntu 24.04 + Docker      │─►│ Ubuntu 24.04 + Python      │◄─│ Kali Linux (desktop)  │
 │  producer (satellite feed) │  │ two-layer verifier         │  │ arpspoof, mitmproxy,  │
 │  signing station (key)     │  │ SOC dashboard              │  │ nmap, tcpdump         │
 │  distribution server       │  │ public keys only           │  │ no repository access  │
 └───────────────────────────┘  └───────────────────────────┘  └──────────────────────┘
```

| VM | Box | vCPU | RAM | Repository |
|---|---|---|---|---|
| eo-ground | `bento/ubuntu-24.04` (linked clone) | 1 | 3 GB | read-only at `/opt/ttp` |
| eo-receiver | `bento/ubuntu-24.04` (linked clone) | 1 | 3 GB | read-only at `/opt/ttp`, Python venv at `/opt/venv` |
| eo-attacker | `kalilinux/rolling` | 2 | 2 GB | none |

Total: about 8 GB RAM for the VMs and 30 GB disk (plus 16 GB of cached Vagrant boxes). An Ubuntu machine takes 4 to 6 minutes to boot.

## Requirements

* VirtualBox 7.2 and Vagrant 2.4 or later. VirtualBox 7.0 froze the guests on Windows hosts where the Windows hypervisor is active (WSL2, Docker Desktop, memory integrity).
* About 35 GB free disk.
* The GDD dataset in `data/raw/gdd/` and the model weights at `outputs/gdd/gdd_convnext_dinov3_v5.pt`, both in the repository folder (the machines mount it read-only). Neither is in the repository: see the main README.
* A Windows host with Git Bash for the scenario and recording scripts, with Vagrant in `C:\Program Files\Vagrant`. On another system, change the `V=` line at the top of the scripts in `scenarios/`.
* **RAM rule: keep at least 4 GB free in Windows on top of the 8 GB the VMs use.** When the host ran with only 5 GB free (browser plus Docker Desktop), running guests locked up. Close the browser (or most tabs) before starting the lab. On the development laptop, `%UserProfile%\.wslconfig` caps WSL2 and Docker Desktop at 4 GB.
* **The Ubuntu machines must keep 1 vCPU.** Where the Windows hypervisor is active (WSL2, Docker Desktop or memory integrity), VirtualBox runs on top of it ("NEM" mode). With 2 vCPUs, the Ubuntu 6.8 kernel's second CPU stalled and about 3 boots in 4 hung (at "Loading essential drivers", or later with `rcu_preempt detected expedited stalls`). With 1 vCPU, 6 of 6 boots passed. WSL2 and Docker Desktop keep working.

* **Kernel boot option `no_timer_check`** (set by `provision/common.sh`). Without it, a boot sometimes stopped with `Kernel panic - not syncing: IO-APIC + timer doesn't work!`. The script also removes leftover image-build options (`autoinstall ds=nocloud-net;s=...`), whose `;` made GRUB silently drop anything written after them.

Tested on the development laptop: a 20-minute watch (ping and SSH to every machine every 30 s) passed 40 of 40 rounds, and 6 of 6 boots passed with 1 vCPU.

## If a machine hangs at boot

Power it off (`VBoxManage controlvm <name> poweroff`) and run `vagrant up <name>` again. Check that the Ubuntu machines still have 1 vCPU and that Windows has enough free RAM.

## Commands (run in this folder)

```bash
vagrant up                      # create and provision all three machines (first time: downloads the boxes)
vagrant up eo-ground eo-receiver
vagrant ssh eo-receiver
vagrant halt                    # stop everything
vagrant destroy -f              # delete the machines (boxes stay cached)
```

## Network

* Adapter 1: Vagrant NAT, for package installs and `vagrant ssh`.
* Adapter 2: the lab network. Promiscuous mode is allowed so a real ARP-spoofing man-in-the-middle works between the machines.
* The host reaches every machine on `192.168.56.x` (for example the SOC dashboard in a browser).

## Deploying the receiver

The receiver loads the layer-2 model from `outputs/gdd/gdd_convnext_dinov3_v5.pt` (see the main README for how to obtain it). With the lab up:

```bash
vagrant ssh eo-receiver -c "sudo bash /opt/ttp/lab/services/receiver/deploy.sh"    # receiver service, model pin, canary images
vagrant ssh eo-receiver -c "sudo bash /opt/ttp/lab/services/dashboard/deploy.sh"   # SOC console on port 8000
bash scripts/reset_receiver_history.sh                                             # clean console for a demo (history is archived, not deleted)
```

## Attack scenarios

Each scenario is run from the host against the live lab (Git Bash on Windows; the scripts call Vagrant). `scenarios/run_all_tests.sh` runs them all (30 to 45 minutes on the 1-vCPU machines).

| Scenario | Script | Attack | Expected result |
|---|---|---|---|
| S1 | `s1_mirror/run_s1.sh` | Mirror swaps the image in transit | REJECTED (`HASH_MISMATCH`) |
| S2 | `s2_stolen_key/run_s2.sh` | Image edited, signed with a stolen key | SUSPECTED by layer 2 |
| S2+ | `s2_ext/run_s2ext.sh` | Same forgery, laundered; key revoked | `KEY_COMPROMISE`, then `KEY_REVOKED` |
| S3 | `s3_cheap_fake/run_s3.sh` | Old real image re-sent | REJECTED (replay) / REVIEW (near-duplicate) |
| S4 | `s4_silent_failure/run_s4.sh` | Detector swapped for a blind one | receiver halts (`DETECTOR_INTEGRITY`) |
| S5 | `s5_dos/run_s5.sh` | Decompression bomb, corrupt and disguised files | REJECTED, receiver keeps running |
| S6 | `s6_geo/run_s6.sh` | Real image with a false location | REVIEW (`GEO_IMPLAUSIBLE`) |
| S7 | `s7_flood/flood.py` | Request flood on the product server | throttled (HTTP 429), partly absorbed |
| S8 | `s8_adversarial/adv_evade.py` | Invisible noise that fools the detector | NOT_DETECTED, then `KEY_COMPROMISE` |
| S9 | `s9_config/run_s9.sh` | Insider edits the trusted-key list | receiver halts (`CONFIG_TAMPERED`) |
