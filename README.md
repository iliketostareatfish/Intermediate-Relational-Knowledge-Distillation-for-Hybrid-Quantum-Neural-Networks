# Quantum FitNets — Intermediate Relational Knowledge Distillation for Hybrid Quantum Networks

Can a classical teacher help a quantum student learn better — not just at the output, but from inside the circuit? This project explores exactly that.

We implement and compare two methods for intermediate relational knowledge distillation from a frozen classical LeNet-5 teacher to a hybrid classical-quantum student network, evaluated on binary retinal OCT classification using OCTMNIST.

---

## the problem

Training variational quantum circuits is hard. As circuits get deeper, gradients vanish exponentially — a phenomenon called the barren plateau — and standard training stalls before the circuit learns anything useful. Existing knowledge distillation approaches only transfer knowledge at the output layer, which does nothing to help the circuit build internal structure during the stages where it needs it most.

---

## what we do

We propose two methods that distill relational geometric knowledge at intermediate points inside the quantum circuit, transferring the structural relationships in the teacher's learned representations rather than their exact values.

### method 1 — quantum state fidelity kd
extracts the intermediate quantum statevector after the first variational block and aligns its pairwise fidelity structure with teacher-encoded quantum states. also includes an optional mse loss at the classical-quantum boundary.

### method 2 — two-phase local expectation-value kd
a two-phase training scheme where phase 1 pre-structures the early circuit layers using a local per-qubit relational loss on pauli-z measurements, then phase 2 fine-tunes the full network with standard ce + kd. avoids statevector access entirely, making it more hardware-compatible in principle.

---

## results

evaluated on octmnist — dme vs normal binary classification, 150 samples per class

| method | accuracy | f1 weighted | roc-auc |
|--------|----------|-------------|---------|
| baseline (ce + kd only) | 67.0% | 66.9% | 69.6% |
| method 1 — full kd | 70.3% | 69.9% | — |
| method 1 — ablation (no mse) | 67.0% | 66.0% | — |
| method 2 — two-phase qfitnets | **81.0%** | **80.8%** | **85.1%** |

---

## structure

```
├── Measurement_Relational_QRKD.ipynb   # method 2 — two phase expectation value kd
├── reportexp5.ipynb                    # method 1 — quantum state fidelity kd
└── lenet_teacher_dme_normal.pth        # pretrained lenet teacher checkpoint
```

---

## setup

```bash
pip install pennylane medmnist scikit-learn torch torchvision
```

you'll need the lenet teacher checkpoint. place it in the root directory or update the path in the notebook.

---

## built with

- [PennyLane](https://pennylane.ai) — quantum circuit simulation and gradients
- [PyTorch](https://pytorch.org) — classical layers and training
- [MedMNIST](https://medmnist.com) — octmnist dataset

---

## citation

if you use this work please cite the relevant papers

- Hasan & Mahdy (2025) — output-level kd in qml
- Park et al. (2019) — relational knowledge distillation
- Tian et al. (2020) — contrastive representation distillation
- Hinton et al. (2015) — knowledge distillation
