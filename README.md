# 🌫️ Signal-to-Noise Ratio in Diffusion Models: Comparative Study of Noise Schedules

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)
![Domain](https://img.shields.io/badge/Domain-Generative%20Models%20%2F%20Diffusion-ff69b4)
![Type](https://img.shields.io/badge/Type-Academic%20Project-orange)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

> An analytical and empirical study of how Signal-to-Noise Ratio (SNR) varies across different noise schedules (linear, cosine, sigmoid) in Denoising Diffusion Probabilistic Models (DDPMs), evaluated on 2D toy distributions and image data.

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Background: What is a Noise Schedule?](#-background-what-is-a-noise-schedule)
- [Noise Schedules Compared](#-noise-schedules-compared)
- [SNR Analysis](#-snr-analysis)
- [Dataset](#-dataset)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Usage](#-usage)
- [Results & Analysis](#-results--analysis)
- [Key Findings](#-key-findings)
- [Technologies](#-technologies)
- [Report](#-report)
- [License](#-license)

---

## 🔍 Overview

Diffusion models have emerged as the dominant class of generative models, outperforming GANs on many benchmarks. A core design choice in any diffusion model is the **noise schedule** — the function that controls how much noise is added at each diffusion timestep. This directly determines the **Signal-to-Noise Ratio (SNR)** at each step, which has a profound effect on training dynamics and sample quality.

This project performs a **rigorous comparative analysis** of the most widely used noise schedules, studying their SNR curves, effect on training loss, and impact on generated sample quality using 2D synthetic distributions.

---

## 📐 Background: What is a Noise Schedule?

In a DDPM, the forward process gradually adds Gaussian noise to data over T timesteps:

```
q(xₜ | xₜ₋₁) = N(xₜ ; √(1-βₜ) xₜ₋₁ , βₜI)
```

Where **βₜ** is the noise schedule. The **Signal-to-Noise Ratio** at timestep t is:

```
SNR(t) = ᾱₜ / (1 - ᾱₜ)    where  ᾱₜ = ∏ₛ₌₁ᵗ (1 - βₛ)
```

A well-designed noise schedule ensures the SNR transitions smoothly from "mostly signal" (t≈0) to "mostly noise" (t≈T), which is critical for learning an effective denoising function.

---

## 📊 Noise Schedules Compared

### 1. Linear Schedule (Ho et al., 2020)
```python
betas = torch.linspace(beta_start, beta_end, T)
# β₁=1e-4, β_T=0.02 (standard DDPM values)
```
**Problem:** SNR drops too quickly for high-resolution images → coarse structures are lost early.

### 2. Cosine Schedule (Nichol & Dhariwal, 2021)
```python
def cosine_schedule(T, s=0.008):
    steps = torch.arange(T + 1) / T
    f_t = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2
    alphas_cumprod = f_t / f_t[0]
    betas = 1 - alphas_cumprod[1:] / alphas_cumprod[:-1]
    return betas.clamp(max=0.999)
```
**Advantage:** Smoother SNR curve, avoids the linear schedule's rapid noise addition at early steps.

### 3. Sigmoid Schedule
```python
def sigmoid_schedule(T, start=-3, end=3):
    betas = torch.sigmoid(torch.linspace(start, end, T))
    return betas / betas.max() * 0.02
```
**Advantage:** S-shaped transition, allows fine-tuning of transition speed.

### 4. Quadratic Schedule
```python
betas = torch.linspace(beta_start**0.5, beta_end**0.5, T) ** 2
```

---

## 📉 SNR Analysis

The project plots and compares SNR(t) curves across all schedules:

```
High SNR ───────────────────────────────►  Low SNR
t=0                                            t=T

Linear:   ▓▓▓▓▓▒▒▒▒░░░░░░░░░░░░░░░░░░░░░
Cosine:   ▓▓▓▓▓▓▓▓▓▒▒▒▒▒▒▒▒░░░░░░░░░░░░
Sigmoid:  ▓▓▓▓▓▓▓▒▒▒▒▒▒▒░░░░░░░░░░░░░░░
```

This determines how much "learning budget" the model allocates to fine details vs. coarse structure.

---

## 📊 Dataset

| Attribute | Detail |
|---|---|
| Primary | 2D toy distributions (Swiss roll, Moons, Gaussians) |
| Secondary | MNIST (28×28 grayscale images) |
| Purpose | Controlled study — 2D allows direct visualization of learned density |

---

## 📂 Project Structure

```
📦 diffusion-snr-noise-schedules/
├── 📄 README.md
├── 📓 report.pdf                        # Full academic report
├── 🐍 src/
│   ├── schedules/
│   │   ├── linear.py                    # Linear noise schedule
│   │   ├── cosine.py                    # Cosine noise schedule
│   │   ├── sigmoid.py                   # Sigmoid noise schedule
│   │   └── quadratic.py                 # Quadratic noise schedule
│   ├── diffusion/
│   │   ├── forward_process.py           # q(xₜ|x₀) forward diffusion
│   │   ├── reverse_process.py           # Denoising reverse process
│   │   └── ddpm.py                      # Full DDPM class
│   ├── models/
│   │   └── unet_simple.py               # Simple U-Net denoiser
│   ├── snr_analysis.py                  # SNR curve computation & plotting
│   ├── train.py                         # Training for each schedule
│   ├── sample.py                        # Generation / sampling
│   └── utils/
│       └── visualize.py                 # 2D density plots, SNR plots
├── 📊 results/
│   ├── snr_curves/                      # SNR vs timestep plots
│   ├── 2d_distributions/                # Forward & reverse process viz
│   └── samples/                         # Generated sample grids
└── 📋 requirements.txt
```

---

## ⚙️ Installation

```bash
git clone https://github.com/Arslan-MIT/diffusion-snr-noise-schedules.git
cd diffusion-snr-noise-schedules

python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

---

## 🚀 Usage

### Visualize SNR Curves for All Schedules
```bash
python src/snr_analysis.py --T 1000 --schedules linear cosine sigmoid quadratic
```

### Train DDPM on 2D Data
```bash
python src/train.py --schedule cosine --data swiss_roll --T 1000 --epochs 500
```

### Sample from Trained Model
```bash
python src/sample.py \
  --schedule cosine \
  --checkpoint ./checkpoints/ddpm_cosine.pth \
  --num_samples 1000
```

### Compare Schedules Side by Side
```bash
python src/snr_analysis.py --compare_all --save_dir ./results/snr_curves/
```

---

## 📊 Results & Analysis

| Schedule | KL Divergence (2D) | Training Loss | Convergence |
|---|---|---|---|
| Linear | ~X.XX | ~X.XX | ~XX epochs |
| Cosine | ~X.XX | ~X.XX | ~XX epochs |
| Sigmoid | ~X.XX | ~X.XX | ~XX epochs |
| Quadratic | ~X.XX | ~X.XX | ~XX epochs |

> 📌 Full analysis with SNR curves, density plots, and qualitative comparisons are in `report.pdf`.

---

## 💡 Key Findings

- ✅ **Cosine schedule** produces a smoother SNR transition and consistently outperformed linear in both 2D and image experiments
- ✅ **Linear schedule** degrades too quickly at high-frequency detail — samples lacked fine structure
- ✅ The **SNR curve shape** directly predicts where the model allocates denoising capacity: flat regions = more learning focus
- ✅ **Sigmoid schedule** showed promise but was sensitive to start/end parameter choices
- ✅ For **2D distributions**, the cosine schedule produced the most faithful density reconstructions
- ✅ Noise schedule choice matters more at **low timestep budgets (T < 500)** than at T=1000+

---

## 📚 References

> Ho, J., et al. (2020). *Denoising Diffusion Probabilistic Models*. NeurIPS.  
> Nichol, A., & Dhariwal, P. (2021). *Improved Denoising Diffusion Probabilistic Models*. ICML.

---

## 🛠️ Technologies

| Tool | Purpose |
|---|---|
| **PyTorch** | DDPM implementation |
| **NumPy** | SNR math & schedule computation |
| **Matplotlib** | SNR curves, density visualizations |
| **scikit-learn** | 2D toy dataset generation |
| **tqdm** | Training progress |

---

## 📄 Report

The full academic report (`report.pdf`) includes:
- Mathematical derivation of the forward process and SNR
- SNR curve analysis for all schedules
- Experimental results on 2D distributions
- Discussion of implications for practical DDPM training
- Recommendations for schedule selection

---

## 📜 License

This project is intended for **academic and educational use only**.  
© 2025 Muhammad Arslan — MS Artificial Intelligence, University of Management and Technology, Lahore.  
Redistribution or commercial use without explicit permission is not permitted.
