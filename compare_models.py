"""
Confronto PINN vs CNN vs LSTM per il problema inverso Gray-Scott.

Pipeline:
  1. Carica dataset pre-generato da disco (o genera al volo)
  2. Divide in training set e test set
  3. Allena una CNN e un LSTM bidirezionale (approcci data-driven) sul training set
  4. Valuta CNN e LSTM sul test set
  5. Allena una PINN (physics-informed) su ogni campione del test set
  6. Confronta accuratezza e tempi, produce grafici comparativi
  7. Salva log.txt con tutti i risultati, riporta errori RELATIVI

Uso:
    python compare_models.py                # default
    python compare_models.py --quick        # veloce per test
    python compare_models.py --n_epochs_dd 500 --n_epochs_pinn 5000
"""

import argparse
import os
import sys
import time
import torch
import torch.nn as nn
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset

from gray_scott_solver import solve_gray_scott
from train_inverse import train_pinn_inverse
from generate_dataset import load_dataset
from logger_utils import TeeLogger, relative_error


# ============================================================
# Modelli data-driven
# ============================================================

class GrayScottCNN(nn.Module):
    """
    CNN per stima parametri (F, K) dal campo (u, v).

    Architettura:
      3 blocchi convolutivi (Conv2d + BatchNorm + ReLU + Pool)
      -> AdaptiveAvgPool -> regressore FC -> (F, K)

    Input:  (B, 2, N, N)   canali u e v
    Output: (B, 2)          stime [F, K]
    """
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(2, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(4),
        )
        self.regressor = nn.Sequential(
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        h = self.features(x)
        h = h.view(h.size(0), -1)
        return self.regressor(h)


class GrayScottLSTM(nn.Module):
    """
    LSTM bidirezionale per stima parametri (F, K) dal campo (u, v).

    Il campo 2D viene letto riga per riga come una sequenza temporale.
    Ogni passo della sequenza e' la concatenazione della riga-u e della riga-v.
      Lunghezza sequenza: N
      Dimensione feature:  2*N

    Input:  (B, 2, N, N)
    Output: (B, 2) -> [F, K]
    """
    def __init__(self, input_row_size, hidden_size=128, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_row_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.2 if num_layers > 1 else 0.0,
        )
        self.regressor = nn.Sequential(
            nn.Linear(hidden_size * 2, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, 2),
        )

    def forward(self, x):
        # x: (B, 2, N, N)
        u = x[:, 0, :, :]                # (B, N, N)
        v = x[:, 1, :, :]                # (B, N, N)
        seq = torch.cat([u, v], dim=2)    # (B, N, 2*N)
        _, (h_n, _) = self.lstm(seq)
        # h_n: (num_layers*2, B, hidden_size)
        h_fwd = h_n[-2]                  # ultimo layer, forward
        h_bwd = h_n[-1]                  # ultimo layer, backward
        h = torch.cat([h_fwd, h_bwd], dim=1)
        return self.regressor(h)


# ============================================================
# Generazione dataset e augmentation
# ============================================================

def generate_comparison_dataset(F_values, K_values, device, N, n_steps, L):
    """Genera soluzioni Gray-Scott per tutte le combinazioni (F, K)."""
    dataset = []
    total = len(F_values) * len(K_values)
    idx = 0
    for F_val in F_values:
        for K_val in K_values:
            idx += 1
            print(f"  [{idx:3d}/{total}] F={F_val:.4f}, K={K_val:.4f} ...")
            sol = solve_gray_scott(
                F=F_val, K=K_val, Du=2e-5, Dv=1e-5,
                L=L, N=N, n_steps=n_steps,
                device=device, seed=42 + idx,
            )
            dataset.append(sol)
    return dataset


def augment_fields(fields, params):
    """
    Data augmentation sfruttando le simmetrie del dominio periodico:
    rotazioni 0/90/180/270 e flip orizzontale.
    Moltiplica il dataset per 8x.

    fields: (n, 2, N, N)
    params: (n, 2)
    """
    aug_fields = [fields]
    aug_params = [params]

    # Rotazioni 90, 180, 270
    for k in [1, 2, 3]:
        aug_fields.append(torch.rot90(fields, k, dims=[2, 3]))
        aug_params.append(params.clone())

    # Flip orizzontale + 4 rotazioni
    flipped = torch.flip(fields, dims=[3])
    for k in [0, 1, 2, 3]:
        aug_fields.append(torch.rot90(flipped, k, dims=[2, 3]))
        aug_params.append(params.clone())

    return torch.cat(aug_fields, dim=0), torch.cat(aug_params, dim=0)


def dataset_to_tensors(dataset):
    """
    Converte lista di soluzioni solver in tensori.
    Ritorna:
      fields: (n, 2, N, N)
      params: (n, 2) con [F, K]
    """
    fields_list = []
    params_list = []
    for sol in dataset:
        field = torch.stack([sol['u'], sol['v']], dim=0)
        fields_list.append(field)
        params_list.append(torch.tensor([sol['F'], sol['K']]))
    return torch.stack(fields_list), torch.stack(params_list)


# ============================================================
# Training e valutazione data-driven
# ============================================================

def train_datadriven(model, train_loader, val_fields, val_params,
                     device, n_epochs, lr, model_name="Model"):
    """
    Training loop per CNN o LSTM.
    Usa early stopping basato sulla validation loss.
    """
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=80, min_lr=1e-6,
    )
    criterion = nn.MSELoss()

    val_f = val_fields.to(device)
    val_p = val_params.to(device)

    history = {'train_loss': [], 'val_loss': []}
    best_val = float('inf')
    best_state = None

    t0 = time.time()
    for epoch in range(1, n_epochs + 1):
        model.train()
        epoch_loss = 0.0
        n_batch = 0
        for batch_f, batch_p in train_loader:
            batch_f = batch_f.to(device)
            batch_p = batch_p.to(device)
            pred = model(batch_f)
            loss = criterion(pred, batch_p)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n_batch += 1

        avg_train = epoch_loss / max(n_batch, 1)

        model.eval()
        with torch.no_grad():
            val_pred = model(val_f)
            val_loss = criterion(val_pred, val_p).item()

        scheduler.step(val_loss)
        history['train_loss'].append(avg_train)
        history['val_loss'].append(val_loss)

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch % max(n_epochs // 10, 1) == 0 or epoch == 1:
            elapsed = time.time() - t0
            print(f"  [{model_name:>4s}] Epoch {epoch:5d}/{n_epochs} | "
                  f"Train: {avg_train:.2e} | Val: {val_loss:.2e} | "
                  f"t: {elapsed:.1f}s")

    if best_state is not None:
        model.load_state_dict(best_state)
    model.to(device)

    train_time = time.time() - t0
    print(f"  [{model_name}] Training completato in {train_time:.1f}s  "
          f"(best val loss: {best_val:.2e})")
    return history, train_time


def evaluate_datadriven(model, test_fields, test_params, device, model_name="Model"):
    """Valuta un modello data-driven sul test set."""
    model.to(device)
    model.eval()

    t0 = time.time()
    with torch.no_grad():
        pred = model(test_fields.to(device)).cpu().numpy()
    inference_time = time.time() - t0

    results = []
    for i in range(len(test_params)):
        F_true = test_params[i, 0].item()
        K_true = test_params[i, 1].item()
        F_pred = float(pred[i, 0])
        K_pred = float(pred[i, 1])
        results.append({
            'F_true': F_true, 'K_true': K_true,
            'F_pred': F_pred, 'K_pred': K_pred,
            'err_F': abs(F_pred - F_true),
            'err_K': abs(K_pred - K_true),
            'rel_F': relative_error(F_pred, F_true),
            'rel_K': relative_error(K_pred, K_true),
        })
    return results, inference_time


# ============================================================
# PINN evaluation (usa il codice esistente)
# ============================================================

def try_load_pinn_results(results_dir, test_dataset):
    """
    Prova a caricare risultati PINN gia' calcolati da una run precedente.
    Cerca nel log.txt della cartella results/ i risultati per i campioni
    che coincidono con il test set.

    Il log contiene blocchi come:
        F_pred = 0.041578  (true: 0.042000, err_abs: 4.22e-04, err_rel: 1.00%)
        K_pred = 0.060457  (true: 0.061000, err_abs: 5.43e-04, err_rel: 0.89%)

    Ritorna:
        cached_results: dict {(F, K): result_dict}
    """
    import re

    log_path = os.path.join(results_dir, 'log.txt')
    if not os.path.exists(log_path):
        return {}

    cached = {}
    try:
        with open(log_path, 'r', encoding='utf-8') as f:
            text = f.read()

        # Pattern per trovare coppie F_pred/K_pred consecutive
        # F_pred = 0.041578  (true: 0.042000, err_abs: 4.22e-04, err_rel: 1.00%)
        pattern = (
            r'F_pred\s*=\s*([\-\d.e]+)\s+\(true:\s*([\d.e]+)'
            r'.*?\n\s*'
            r'K_pred\s*=\s*([\-\d.e]+)\s+\(true:\s*([\d.e]+)'
        )

        for m in re.finditer(pattern, text):
            F_pred = float(m.group(1))
            F_true = float(m.group(2))
            K_pred = float(m.group(3))
            K_true = float(m.group(4))

            key = (round(F_true, 5), round(K_true, 5))
            cached[key] = {
                'F_true': F_true, 'K_true': K_true,
                'F_pred': F_pred, 'K_pred': K_pred,
                'err_F': abs(F_pred - F_true),
                'err_K': abs(K_pred - K_true),
                'rel_F': relative_error(F_pred, F_true),
                'rel_K': relative_error(K_pred, K_true),
            }

    except Exception as e:
        print(f"  [WARN] Impossibile parsare log PINN da {log_path}: {e}")
        return {}

    if cached:
        print(f"  Trovati {len(cached)} risultati PINN in {log_path}")
    return cached


def run_pinn_on_test(test_dataset, device, pinn_args, save_dir,
                     reuse_results_dir='results'):
    """
    Allena una PINN per ogni campione di test.
    Prima prova a riusare risultati gia' calcolati dalla PINN inverse.
    """
    results = []
    times = []

    # Prova a caricare risultati esistenti
    cached = try_load_pinn_results(reuse_results_dir, test_dataset)

    for i, sol in enumerate(test_dataset):
        key = (round(sol['F'], 5), round(sol['K'], 5))

        # Controlla se il risultato esiste gia'
        if key in cached:
            print(f"\n  Campione {i}: F={sol['F']:.4f}, K={sol['K']:.4f} "
                  f"-> RIUSATO da risultati precedenti "
                  f"(rel_F={cached[key]['rel_F']:.2%}, rel_K={cached[key]['rel_K']:.2%})")
            results.append(cached[key])
            times.append(0.0)  # Nessun tempo di training
            continue

        rng = np.random.RandomState(999 + i)
        F_init = sol['F'] + rng.uniform(-0.015, 0.015)
        K_init = sol['K'] + rng.uniform(-0.015, 0.015)
        F_init = max(F_init, 0.005)
        K_init = max(K_init, 0.005)

        tag = f"pinn_test_{i}"
        t0 = time.time()
        res = train_pinn_inverse(
            solution=sol,
            device=device,
            n_epochs=pinn_args['n_epochs'],
            lr_net=pinn_args.get('lr_net', 1e-3),
            lr_params=pinn_args.get('lr_params', 1e-3),
            lambda_data=pinn_args.get('lambda_data', 1.0),
            lambda_pde=pinn_args.get('lambda_pde', 10.0),
            n_data=pinn_args.get('n_data', 0),
            n_colloc=pinn_args.get('n_colloc', 4000),
            F_init=F_init, K_init=K_init,
            hidden_dim=pinn_args.get('hidden_dim', 160),
            n_hidden=pinn_args.get('n_hidden', 6),
            n_freq=pinn_args.get('n_freq', 10),
            save_dir=save_dir, tag=tag,
            warmup_epochs=pinn_args.get('warmup_epochs', 1000),
            target_rel_error=pinn_args.get('target_rel_error', 0.02),
            patience=pinn_args.get('patience', 1000),
            min_epochs=pinn_args.get('min_epochs', 3000),
        )
        elapsed = time.time() - t0
        times.append(elapsed)
        results.append(res)

    return results, times


# ============================================================
# Grafici comparativi
# ============================================================

def plot_training_curves(hist_cnn, hist_lstm, save_dir):
    """Curve di loss per CNN e LSTM durante il training."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, hist, name in [(axes[0], hist_cnn, 'CNN'), (axes[1], hist_lstm, 'LSTM')]:
        ep = np.arange(1, len(hist['train_loss']) + 1)
        ax.semilogy(ep, hist['train_loss'], label='Train', alpha=0.8)
        ax.semilogy(ep, hist['val_loss'], label='Validation', alpha=0.8)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('MSE Loss')
        ax.set_title(f'{name} - Training curves')
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fname = os.path.join(save_dir, 'comparison_training_curves.png')
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"  Plot training curves salvato: {fname}")


def plot_comparison_bars(res_cnn, res_lstm, res_pinn, save_dir):
    """
    Bar chart degli errori RELATIVI su F e K per ogni campione di test,
    con barre raggruppate per metodo.
    """
    n_test = len(res_cnn)
    x = np.arange(n_test)
    width = 0.25

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Errore relativo su F
    ax = axes[0]
    ax.bar(x - width, [r['rel_F'] * 100 for r in res_cnn], width,
           label='CNN', color='#2196F3')
    ax.bar(x,         [r['rel_F'] * 100 for r in res_lstm], width,
           label='LSTM', color='#FF9800')
    ax.bar(x + width, [r['rel_F'] * 100 for r in res_pinn], width,
           label='PINN', color='#4CAF50')
    ax.set_xticks(x)
    ax.set_xticklabels([f"#{i}" for i in range(n_test)], fontsize=9)
    ax.set_ylabel('Errore relativo F (%)')
    ax.set_title('Errore RELATIVO su F (feed rate)')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    # Errore relativo su K
    ax = axes[1]
    ax.bar(x - width, [r['rel_K'] * 100 for r in res_cnn], width,
           label='CNN', color='#2196F3')
    ax.bar(x,         [r['rel_K'] * 100 for r in res_lstm], width,
           label='LSTM', color='#FF9800')
    ax.bar(x + width, [r['rel_K'] * 100 for r in res_pinn], width,
           label='PINN', color='#4CAF50')
    ax.set_xticks(x)
    ax.set_xticklabels([f"#{i}" for i in range(n_test)], fontsize=9)
    ax.set_ylabel('Errore relativo K (%)')
    ax.set_title('Errore RELATIVO su K (kill rate)')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    fname = os.path.join(save_dir, 'comparison_errors_bar.png')
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"  Plot errori bar salvato: {fname}")


def plot_scatter_pred_vs_true(res_cnn, res_lstm, res_pinn, save_dir):
    """Scatter plot: parametri predetti vs veri per i tre metodi."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ax, param, label in [(axes[0], 'F', 'F (feed rate)'),
                              (axes[1], 'K', 'K (kill rate)')]:
        true_vals = [r[f'{param}_true'] for r in res_cnn]
        mn, mx = min(true_vals), max(true_vals)
        margin = (mx - mn) * 0.1
        lims = [mn - margin, mx + margin]

        ax.plot(lims, lims, 'k--', alpha=0.5, linewidth=1, label='Ideale')
        ax.scatter([r[f'{param}_true'] for r in res_cnn],
                   [r[f'{param}_pred'] for r in res_cnn],
                   marker='s', s=80, alpha=0.8, label='CNN', color='#2196F3')
        ax.scatter([r[f'{param}_true'] for r in res_lstm],
                   [r[f'{param}_pred'] for r in res_lstm],
                   marker='^', s=80, alpha=0.8, label='LSTM', color='#FF9800')
        ax.scatter([r[f'{param}_true'] for r in res_pinn],
                   [r[f'{param}_pred'] for r in res_pinn],
                   marker='o', s=80, alpha=0.8, label='PINN', color='#4CAF50')

        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_xlabel(f'{param} vero')
        ax.set_ylabel(f'{param} predetto')
        ax.set_title(f'{label}: predetto vs vero')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')

    plt.tight_layout()
    fname = os.path.join(save_dir, 'comparison_scatter.png')
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"  Plot scatter salvato: {fname}")


def plot_summary(res_cnn, res_lstm, res_pinn,
                 time_cnn_train, time_lstm_train,
                 time_cnn_inf, time_lstm_inf, times_pinn,
                 save_dir):
    """Figura riepilogativa con errori medi RELATIVI e tempi."""
    methods = ['CNN', 'LSTM', 'PINN']

    mean_rel_F = [
        np.mean([r['rel_F'] for r in res_cnn]) * 100,
        np.mean([r['rel_F'] for r in res_lstm]) * 100,
        np.mean([r['rel_F'] for r in res_pinn]) * 100,
    ]
    mean_rel_K = [
        np.mean([r['rel_K'] for r in res_cnn]) * 100,
        np.mean([r['rel_K'] for r in res_lstm]) * 100,
        np.mean([r['rel_K'] for r in res_pinn]) * 100,
    ]
    # Tempo per campione di test (training + inference)
    n_test = len(res_cnn)
    time_per_sample = [
        time_cnn_train / max(n_test, 1) + time_cnn_inf / max(n_test, 1),
        time_lstm_train / max(n_test, 1) + time_lstm_inf / max(n_test, 1),
        np.mean(times_pinn),
    ]

    colors = ['#2196F3', '#FF9800', '#4CAF50']

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Errore relativo medio F
    ax = axes[0]
    bars = ax.bar(methods, mean_rel_F, color=colors, alpha=0.85, edgecolor='black')
    ax.set_ylabel('Errore relativo medio F (%)')
    ax.set_title('Errore relativo medio su F')
    ax.grid(True, alpha=0.3, axis='y')
    for bar, val in zip(bars, mean_rel_F):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f'{val:.2f}%', ha='center', va='bottom', fontsize=9)

    # Errore relativo medio K
    ax = axes[1]
    bars = ax.bar(methods, mean_rel_K, color=colors, alpha=0.85, edgecolor='black')
    ax.set_ylabel('Errore relativo medio K (%)')
    ax.set_title('Errore relativo medio su K')
    ax.grid(True, alpha=0.3, axis='y')
    for bar, val in zip(bars, mean_rel_K):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f'{val:.2f}%', ha='center', va='bottom', fontsize=9)

    # Tempo per campione
    ax = axes[2]
    bars = ax.bar(methods, time_per_sample, color=colors, alpha=0.85, edgecolor='black')
    ax.set_ylabel('Tempo medio per campione (s)')
    ax.set_title('Costo computazionale')
    ax.grid(True, alpha=0.3, axis='y')
    for bar, val in zip(bars, time_per_sample):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f'{val:.1f}s', ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    fname = os.path.join(save_dir, 'comparison_summary.png')
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"  Plot riepilogo salvato: {fname}")


# ============================================================
# Main
# ============================================================

def parse_args():
    p = argparse.ArgumentParser(description='Confronto PINN vs CNN vs LSTM')
    p.add_argument('--device', type=str, default='auto')
    p.add_argument('--save_dir', type=str, default='results_comparison')
    p.add_argument('--dataset_path', type=str,
                   default='data/gray_scott_dataset.pt',
                   help='Percorso dataset pre-generato (.pt)')

    # Solver (usato solo se dataset non trovato)
    p.add_argument('--N', type=int, default=64,
                   help='Punti griglia per lato')
    p.add_argument('--n_steps', type=int, default=30000,
                   help='Passi temporali solver')
    p.add_argument('--L', type=float, default=2.5)

    # Griglia parametri per dataset (usata solo se no cache)
    p.add_argument('--n_F', type=int, default=6,
                   help='Punti in F per la griglia')
    p.add_argument('--n_K', type=int, default=6,
                   help='Punti in K per la griglia')
    p.add_argument('--F_min', type=float, default=0.020)
    p.add_argument('--F_max', type=float, default=0.055)
    p.add_argument('--K_min', type=float, default=0.045)
    p.add_argument('--K_max', type=float, default=0.065)
    p.add_argument('--test_fraction', type=float, default=0.25,
                   help='Frazione di campioni per il test set')

    # Training data-driven
    p.add_argument('--n_epochs_dd', type=int, default=600,
                   help='Epoche training CNN/LSTM')
    p.add_argument('--lr_dd', type=float, default=1e-3,
                   help='Learning rate CNN/LSTM')
    p.add_argument('--batch_size', type=int, default=16)
    p.add_argument('--no_augment', action='store_true',
                   help='Disabilita data augmentation')

    # PINN (allineati con main.py)
    p.add_argument('--n_epochs_pinn', type=int, default=10000)
    p.add_argument('--n_data_pinn', type=int, default=0,
                   help='Punti dati PINN (0 = tutti gli snapshot disponibili)')
    p.add_argument('--n_colloc_pinn', type=int, default=4000)
    p.add_argument('--warmup_pinn', type=int, default=1000)
    p.add_argument('--lambda_pde_pinn', type=float, default=10.0,
                   help='Peso loss PDE per PINN')
    p.add_argument('--target_rel_error_pinn', type=float, default=0.02,
                   help='Target errore relativo per early stopping PINN')
    p.add_argument('--patience_pinn', type=int, default=1000)
    p.add_argument('--min_epochs_pinn', type=int, default=3000)

    # Quick
    p.add_argument('--quick', action='store_true',
                   help='Modalita rapida per test')

    return p.parse_args()


def get_device(device_str):
    if device_str == 'auto':
        if torch.cuda.is_available():
            dev = torch.device('cuda')
            print(f"GPU: {torch.cuda.get_device_name(0)}")
        else:
            dev = torch.device('cpu')
            print("GPU non disponibile, uso CPU")
    else:
        dev = torch.device(device_str)
    return dev


def load_or_generate(args, device):
    """Carica dataset da disco se esiste, altrimenti genera al volo."""
    if os.path.exists(args.dataset_path):
        print(f"  Caricamento dataset da: {args.dataset_path}")
        dataset = load_dataset(args.dataset_path)
        # Assicurati che tutti abbiano la stessa griglia N
        # Filtra per N compatibile
        N_target = dataset[0]['N'] if dataset else args.N
        dataset = [s for s in dataset if s['N'] == N_target]
        return dataset, N_target
    else:
        print(f"  Dataset non trovato in {args.dataset_path}")
        print(f"  Generazione al volo...")
        print(f"  (Esegui 'python generate_dataset.py' per generare il dataset)")
        F_values = np.linspace(args.F_min, args.F_max, args.n_F).tolist()
        K_values = np.linspace(args.K_min, args.K_max, args.n_K).tolist()
        dataset = generate_comparison_dataset(
            F_values, K_values, device, args.N, args.n_steps, args.L,
        )
        return dataset, args.N


def main():
    args = parse_args()
    device = get_device(args.device)
    os.makedirs(args.save_dir, exist_ok=True)

    # Setup logging
    logger = TeeLogger(os.path.join(args.save_dir, 'log.txt'))
    sys.stdout = logger

    if args.quick:
        args.N = 48
        args.n_steps = 8000
        args.n_F = 5
        args.n_K = 5
        args.n_epochs_dd = 300
        args.n_epochs_pinn = 2000
        args.n_data_pinn = 0
        args.n_colloc_pinn = 1000
        args.warmup_pinn = 500
        args.lambda_pde_pinn = 10.0
        args.target_rel_error_pinn = 0.05
        args.patience_pinn = 500
        args.min_epochs_pinn = 1000
        print("\n*** QUICK MODE ***\n")

    # ==============================================================
    # FASE 1: Caricamento/generazione dataset
    # ==============================================================
    print("=" * 60)
    print("  FASE 1: Caricamento dataset Gray-Scott")
    print("=" * 60)

    t0 = time.time()
    full_dataset, N_grid = load_or_generate(args, device)
    t_gen = time.time() - t0
    total_samples = len(full_dataset)
    print(f"\n  Dataset pronto in {t_gen:.1f}s ({total_samples} campioni, N={N_grid})")

    # Split train / test
    n_test = max(2, int(total_samples * args.test_fraction))
    n_train = total_samples - n_test

    rng = np.random.RandomState(42)
    indices = rng.permutation(total_samples)
    train_indices = indices[:n_train]
    test_indices = indices[n_train:]

    train_dataset = [full_dataset[i] for i in train_indices]
    test_dataset = [full_dataset[i] for i in test_indices]
    print(f"  Train: {n_train} campioni, Test: {n_test} campioni")

    # Converti in tensori
    train_fields, train_params = dataset_to_tensors(train_dataset)
    test_fields, test_params = dataset_to_tensors(test_dataset)

    # Data augmentation sul training set
    if not args.no_augment:
        train_fields_aug, train_params_aug = augment_fields(train_fields, train_params)
        print(f"  Augmentation: {len(train_fields)} -> {len(train_fields_aug)} campioni")
    else:
        train_fields_aug = train_fields
        train_params_aug = train_params

    train_loader = DataLoader(
        TensorDataset(train_fields_aug, train_params_aug),
        batch_size=args.batch_size, shuffle=True, drop_last=False,
    )

    # ==============================================================
    # FASE 2: Training CNN
    # ==============================================================
    print("\n" + "=" * 60)
    print("  FASE 2: Training CNN")
    print("=" * 60)

    cnn_model = GrayScottCNN()
    hist_cnn, time_cnn_train = train_datadriven(
        cnn_model, train_loader, test_fields, test_params,
        device, args.n_epochs_dd, args.lr_dd, model_name="CNN",
    )

    # ==============================================================
    # FASE 3: Training LSTM
    # ==============================================================
    print("\n" + "=" * 60)
    print("  FASE 3: Training LSTM")
    print("=" * 60)

    lstm_model = GrayScottLSTM(input_row_size=2 * N_grid)
    hist_lstm, time_lstm_train = train_datadriven(
        lstm_model, train_loader, test_fields, test_params,
        device, args.n_epochs_dd, args.lr_dd, model_name="LSTM",
    )

    # ==============================================================
    # FASE 4: Valutazione CNN e LSTM sul test set
    # ==============================================================
    print("\n" + "=" * 60)
    print("  FASE 4: Valutazione CNN e LSTM")
    print("=" * 60)

    res_cnn, time_cnn_inf = evaluate_datadriven(
        cnn_model, test_fields, test_params, device, "CNN")
    res_lstm, time_lstm_inf = evaluate_datadriven(
        lstm_model, test_fields, test_params, device, "LSTM")

    print(f"  CNN  inference: {time_cnn_inf:.4f}s per {n_test} campioni")
    print(f"  LSTM inference: {time_lstm_inf:.4f}s per {n_test} campioni")

    # ==============================================================
    # FASE 5: PINN su campioni di test
    # ==============================================================
    print("\n" + "=" * 60)
    print("  FASE 5: Training PINN sui campioni di test")
    print("=" * 60)

    pinn_args = {
        'n_epochs': args.n_epochs_pinn,
        'n_data': args.n_data_pinn,
        'n_colloc': args.n_colloc_pinn,
        'warmup_epochs': args.warmup_pinn,
        'hidden_dim': 160,
        'n_hidden': 6,
        'n_freq': 10,
        'lambda_pde': args.lambda_pde_pinn,
        'target_rel_error': args.target_rel_error_pinn,
        'patience': args.patience_pinn,
        'min_epochs': args.min_epochs_pinn,
    }
    res_pinn_full, times_pinn = run_pinn_on_test(
        test_dataset, device, pinn_args, args.save_dir)

    # Formatta risultati PINN come lista di dict semplici
    res_pinn = []
    for r in res_pinn_full:
        res_pinn.append({
            'F_true': r['F_true'], 'K_true': r['K_true'],
            'F_pred': r['F_pred'], 'K_pred': r['K_pred'],
            'err_F': r['err_F'], 'err_K': r['err_K'],
            'rel_F': r.get('rel_F', relative_error(r['F_pred'], r['F_true'])),
            'rel_K': r.get('rel_K', relative_error(r['K_pred'], r['K_true'])),
        })

    # ==============================================================
    # FASE 6: Confronto e grafici
    # ==============================================================
    print("\n" + "=" * 60)
    print("  FASE 6: Confronto risultati")
    print("=" * 60)

    # Tabella riepilogativa con errori RELATIVI
    print(f"\n  {'#':<3} {'F_true':>7} | "
          f"{'CNN_F':>7} {'rel%':>7} | "
          f"{'LSTM_F':>7} {'rel%':>7} | "
          f"{'PINN_F':>7} {'rel%':>7}")
    print("  " + "-" * 75)
    for i in range(n_test):
        print(f"  {i:<3} {res_cnn[i]['F_true']:>7.4f} | "
              f"{res_cnn[i]['F_pred']:>7.4f} {res_cnn[i]['rel_F']:>6.2%} | "
              f"{res_lstm[i]['F_pred']:>7.4f} {res_lstm[i]['rel_F']:>6.2%} | "
              f"{res_pinn[i]['F_pred']:>7.4f} {res_pinn[i]['rel_F']:>6.2%}")

    print(f"\n  {'#':<3} {'K_true':>7} | "
          f"{'CNN_K':>7} {'rel%':>7} | "
          f"{'LSTM_K':>7} {'rel%':>7} | "
          f"{'PINN_K':>7} {'rel%':>7}")
    print("  " + "-" * 75)
    for i in range(n_test):
        print(f"  {i:<3} {res_cnn[i]['K_true']:>7.4f} | "
              f"{res_cnn[i]['K_pred']:>7.4f} {res_cnn[i]['rel_K']:>6.2%} | "
              f"{res_lstm[i]['K_pred']:>7.4f} {res_lstm[i]['rel_K']:>6.2%} | "
              f"{res_pinn[i]['K_pred']:>7.4f} {res_pinn[i]['rel_K']:>6.2%}")

    # Errori medi (assoluti E relativi)
    print("\n  ERRORI MEDI (assoluti e RELATIVI):")
    for name, res in [('CNN', res_cnn), ('LSTM', res_lstm), ('PINN', res_pinn)]:
        mF = np.mean([r['err_F'] for r in res])
        mK = np.mean([r['err_K'] for r in res])
        rF = np.mean([r['rel_F'] for r in res])
        rK = np.mean([r['rel_K'] for r in res])
        print(f"    {name:>4s}:  err_F={mF:.2e} (rel: {rF:.2%}),  "
              f"err_K={mK:.2e} (rel: {rK:.2%})")

    # Tempi
    print("\n  TEMPI:")
    print(f"    CNN  training:  {time_cnn_train:.1f}s")
    print(f"    LSTM training:  {time_lstm_train:.1f}s")
    print(f"    CNN  inference: {time_cnn_inf:.4f}s  ({n_test} campioni)")
    print(f"    LSTM inference: {time_lstm_inf:.4f}s  ({n_test} campioni)")
    print(f"    PINN per campione: {np.mean(times_pinn):.1f}s  (media su {n_test})")

    # Grafici
    plot_training_curves(hist_cnn, hist_lstm, args.save_dir)
    plot_comparison_bars(res_cnn, res_lstm, res_pinn, args.save_dir)
    plot_scatter_pred_vs_true(res_cnn, res_lstm, res_pinn, args.save_dir)
    plot_summary(res_cnn, res_lstm, res_pinn,
                 time_cnn_train, time_lstm_train,
                 time_cnn_inf, time_lstm_inf, times_pinn,
                 args.save_dir)

    print(f"\n  Tutti i risultati salvati in: {os.path.abspath(args.save_dir)}/")
    print(f"  Log salvato in: {os.path.join(os.path.abspath(args.save_dir), 'log.txt')}")
    print("  Done.\n")

    sys.stdout = logger.terminal
    logger.close()


if __name__ == '__main__':
    main()
