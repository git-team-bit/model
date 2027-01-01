# Pretrained Video-Generation Models & Warehouse Data Research (Module 2)

This document summarizes pretrained video/world-model backbones evaluated for **WorldForge** and practical dataset sources for training real warehouse navigation policies.

---

## 1. Pretrained Video-Generation Models Comparison

| Model / Family | Parameter Sizes | VAE / Tokenizer | License | Fit for Interactive WorldForge |
| :--- | :--- | :--- | :--- | :--- |
| **Wan2.1 / Wan2.2** (Alibaba / Wan AI) | **1.3B**, 14B (Wan2.1); 5B, 14B, 27B MoE (Wan2.2) | **Wan-VAE** (3D causal video VAE) | **Apache 2.0** | **Best open lightweight DiT base (1.3B)** for LoRA/action fine-tuning + permissive license |
| **LTX-Video / LTX-2.5** (Lightricks) | **2B** (LTX-Video), 22B (LTX-2.5) | Custom spatial-temporal latent compression | Open weights (check repo terms) | Strong **speed-focused 2B DiT** designed for near-real-time video generation |
| **CogVideoX** (Zhipu AI) | **2B**, 5B, 10B | 3D causal video VAE | CogVideoX License (commercial allowed with safety clauses) | Good 3D causal VAE reference; heavier for real-time frame-by-frame streaming |
| **NVIDIA Cosmos-Predict** | **2B**, **7B**, 14B+ | Physical AI video tokenizers | NVIDIA Open Model License | Purpose-built for **physical AI / robotics simulation**; heavier VRAM requirements |
| **DIAMOND / Oasis / Genie** (World Model Paradigms) | ~100M–500M+ | Spatial/causal latents or pixel diffusion | Research / open codebases (varies) | **Best architectural match** for frame-by-frame discrete/continuous action control + Diffusion Forcing |

---

## 2. Recommended Adoption Strategy for WorldForge

1. **Current MVP (`TinyVAE` + `ActionDiT`):**
   - Lightweight, zero external weight downloads, supports **Diffusion Forcing** + **2-step rollout consistency loss** + **4-step Euler flow matching**.
   - Suitable for quick smoke tests, synthetic warehouse verification, and low-VRAM prototyping.
2. **Pretrained VAE Upgrade (Next Step):**
   - Swap `TinyVAE` for a pretrained VAE (e.g., **Wan-VAE** or **CogVideoX 3D causal VAE** for high visual fidelity, or a **distilled tiny decoder / TAESD-style VAE** when decoding latency bottlenecks WebRTC FPS).
   - Keep `ActionDiT` operating in that frozen VAE's latent space (`Config.latent_ch` and `Config.vae_down` adjusted to match).
3. **Pretrained Video DiT Fine-Tuning (Production Scale):**
   - Adapt **Wan2.1-1.3B** (Apache 2.0) or **LTX-Video (2B)** with:
     - LoRA adapters + **AdaLN-Zero** action embeddings (`MOVE_FORWARD`, `MOVE_BACKWARD`, `TURN_LEFT`, `TURN_RIGHT`, `PICK_OBJECT`, `NOOP`),
     - **Diffusion Forcing + Rollout Consistency** to suppress long-horizon drift,
     - **Consistency / Shortcut Distillation** (`50` steps → `2–4` steps) for interactive WebRTC framerates.

---

## 3. Sourcing Real Warehouse Training Data & Action Labels

To train a usable `checkpoints/best.pt` on real or photorealistic warehouse scenes, `train.py` expects paired videos + aligned frame-level action files under `dataset/`:

- **Recommended Data Sources:**
  1. **NVIDIA Isaac Sim (Synthetic Data Generation / Warehouse USD scenes):** Record first-person AMR camera streams (`videos/*.mp4`) while logging controller actions (`actions/*.json`) at every frame.
  2. **AI Habitat / HM3D / Gibson Indoor Nav:** Capture indoor navigation trajectories with discrete `MOVE_FORWARD`, `TURN_LEFT`, `TURN_RIGHT` steps.
  3. **Custom Recorded Warehouse Video + Manual/Telemetry Labels:** Record real aisle walkthroughs and log action per frame index (`[{"frame": 0, "action": "NOOP"}, {"frame": 1, "action": "MOVE_FORWARD"}, ...]`).

- **Alignment Rule Used by `dataset.py` & `ActionDiT`:**
  - `actions[i]` is the action that produced `frames[i]` (`actions[0]` = `NOOP`).
  - Run `python evaluate.py --checkpoint checkpoints/best.pt` after training to verify **action contrast (`action_gain > 0`)** and **long-run scene consistency**.
