# HorizonRec: Align-for-Fusion for Cross-domain Sequential Recommendation

> **Paper**: [Align-for-Fusion: Harmonizing Triple Preferences via Dual-oriented Diffusion for Cross-domain Sequential Recommendation](https://arxiv.org/pdf/2508.05074)  
> **Conference**: ACM KDD 2026  
> **Authors**: Yongfu Zha, Xinxin Dong, Haokai Ma*, Yonghui Yang, Xiaodong Wang  
> **Code Repository**: https://github.com/YongfuZha/HorizonRec

![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-blue)
![PyTorch 2.4+](https://img.shields.io/badge/PyTorch-2.4%2B-orange)

## 📌 Overview

**HorizonRec** is a novel cross-domain sequential recommendation (CDSR) framework that introduces the **align-for-fusion** paradigm to harmonize user preferences from **source**, **target**, and **mixed** domains. Unlike conventional *align-then-fusion* methods, HorizonRec leverages **dual-oriented diffusion models** guided by a **mixed-conditioned distribution retrieval (MDR)** strategy to achieve fine-grained, target-aware preference fusion—leading to more accurate and robust recommendations.

### Key Innovations

- **Align-for-Fusion Paradigm**: Alignment is performed *for the purpose of fusion*, not as a separate step
- **Dual-oriented Preference Diffusion (DPD)**: Simultaneously diffuses source and target representations under mixed-domain guidance
- **Mixed-conditioned Distribution Retrieval (MDR)**: Retrieves behaviorally consistent noise priors to stabilize diffusion and suppress irrelevant domain interference

## 🛠️ Installation

### Requirements
- Python 3.8.18
- PyTorch 2.4.1+cu121
- NumPy

### Setup
```bash
# Install PyTorch with CUDA support
pip install torch==2.4.1 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install other dependencies
pip install numpy
```

## 📊 Datasets

We evaluate HorizonRec on four real-world CDSR settings from two platforms:

| Dataset | Domain | Users | Items | Interactions | Density |
|---------|--------|-------|-------|--------------|---------|
| Amazon Toy->Game | Toy | 7,994 | 37,840 | 113,605 | 0.0376% |
| Amazon Game->Toy | Game | 7,994 | 11,735 | 82,855 | 0.1211% |
| Douban Book->Music | Book | 6,367 | 50,448 | 189,971 | 0.0591% |
| Douban Music->Book | Music | 6,367 | 36,504 | 181,570 | 0.0781% |

## 🚀 Quick Start

### Training Commands

**For the Amazon Game->Toy setting:**
```bash
python main.py --device=cuda:0 --dataset=game-toy --target_dataset=toy --w=0.4 --diffusion_loss_weight=0.5 --interval=37868 --random_seed=110
```

**For the Amazon Toy->Game setting:**
```bash
python main.py --device=cuda:0 --dataset=toy-game --target_dataset=game --w=0.3 --diffusion_loss_weight=0.5 --interval=37868 --random_seed=2025
```

**For the Douban Music->Book setting:**
```bash
python main.py --device=cuda:0 --dataset=douban_music_book --target_dataset=douban_book --w=0.6 --diffusion_loss_weight=0.1 --interval=50448 --random_seed=2025
```

**For the Douban Book->Music setting:**
```bash
python main.py --device=cuda:0 --dataset=douban_book_music --target_dataset=douban_music --w=0.9 --diffusion_loss_weight=0.1 --interval=50448 --random_seed=2025
```

## 📈 Main Results

Comparison with state-of-the-art baselines on HR@10 and NDCG@10:

| Method | Book->Music | Music->Book | Game->Toy | Toy->Game |
|--------|------------|------------|----------|----------|
| Tri-CDR | 0.0955/0.0506 | 0.1083/0.0538 | 0.0481/0.0337 | 0.0896/0.0556 |
| ABXI | 0.0978/0.0506 | 0.1093/0.0551 | 0.0471/0.0321 | 0.0916/0.0566 |
| **HorizonRec** | **0.1067/0.0555** | **0.1166/0.0604** | **0.0517/0.0361** | **0.0949/0.0602** |
| Improvement | +8.22%/+8.19% | +5.90%/+7.47% | +5.08%/+6.49% | +3.04%/+4.15% |

## 📝 Citation

If you find this work helpful, please cite our paper:
```bibtex
@article{zha2025align,
  title={Align-for-Fusion: Harmonizing Triple Preferences via Dual-oriented Diffusion for Cross-domain Sequential Recommendation},
  author={Zha, Yongfu and Dong, Xinxin and Ma, Haokai and Yang, Yonghui and Wang, Xiaodong},
  journal={arXiv preprint arXiv:2508.05074},
  year={2025}
}
```