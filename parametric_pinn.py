"""
Parametric Inverse PINN per il sistema Gray-Scott.

Paradigma: dato un campo (u, v) osservato (anche con snapshot temporali),
predice ISTANTANEAMENTE i parametri (F, K) che lo hanno generato,
SENZA ri-addestramento.

Architettura: CNN encoder che legge i campi 2D -> (F, K).
  - Input: stack di campi (u, v) eventualmente multi-temporali
  - Encoder: ResNet-like CNN con global average pooling
  - Output: (F_pred, K_pred)
  - Loss: MSE sui parametri + opzionale vincolo PDE come regolarizzatore

Dopo il training su N simulazioni note, il modello puo' predire (F, K)
per qualsiasi nuova simulazione con un singolo forward pass (~ms).

Uso:
    python parametric_pinn.py                # default
    python parametric_pinn.py --quick        # test rapido
    python parametric_pinn.py --n_epochs 200 --hidden_channels 64
"""

import argparse
import os
import sys
import time
import math
import torch
import torch.nn as nn
import torch.nn.functional as F_torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from gray_scott_solver import solve_gray_scott
from generate_dataset import load_dataset
from logger_utils import TeeLogger, relative_error


# ============================================================
# 1. Modello: CNN Encoder per inversione parametrica
# ============================================================

class ResBlock(nn.Module):
    """Blocco residuale con 2 convoluzioni + skip connection."""
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = x
        x = F_torch.gelu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return F_torch.gelu(x + residual)


class ParametricInverseEncoder(nn.Module):
    """
    CNN encoder: campi (u, v) -> (F, K).

    Input: (B, C_in, H, W) dove C_in = 2 * n_snapshots
           (canali u e v per ogni snapshot temporale usato)
    Output: (B, 2) = (F_pred, K_pred)
    """
    def __init__(self, in_channels=2, hidden_channels=64, n_res_blocks=4,
                 F_range=(0.015, 0.060), K_range=(0.040, 0.070)):
        super().__init__()
        self.F_min, self.F_max = F_range
        self.K_min, self.K_max = K_range

        # Stem: da in_channels a hidden_channels
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 5, padding=2),
            nn.BatchNorm2d(hidden_channels),
            nn.GELU(),
        )

        # Blocchi residuali con downsampling progressivo
        layers = []
        ch = hidden_channels
        for i in range(n_res_blocks):
            layers.append(ResBlock(ch))
            if i < n_res_blocks - 1:
                # Downsample: raddoppia canali, dimezza risoluzione
                ch_next = min(ch * 2, 512)
                layers.append(nn.Conv2d(ch, ch_next, 3, stride=2, padding=1))
                layers.append(nn.BatchNorm2d(ch_next))
                layers.append(nn.GELU())
                ch = ch_next

        self.encoder = nn.Sequential(*layers)
        self.final_channels = ch

        # Head: global average pooling + MLP -> (F, K)
        self.head = nn.Sequential(
            nn.Linear(ch, ch),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(ch, ch // 2),
            nn.GELU(),
            nn.Linear(ch // 2, 2),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        # Output bias ai valori medi: F~0.035, K~0.055
        with torch.no_grad():
            self.head[-1].bias[0] = 0.035
            self.head[-1].bias[1] = 0.055

    def forward(self, x):
        """
        x: (B, C_in, H, W) campi u,v (eventualmente multi-snapshot)
        Ritorna: (B, 2) = (F_pred, K_pred) valori assoluti
        """
        h = self.stem(x)
        h = self.encoder(h)
        # Global average pooling
        h = h.mean(dim=[2, 3])  # (B, C)
        return self.head(h)


# Alias per compatibilita'
ParametricPINN = ParametricInverseEncoder


# ============================================================
# 2. Preparazione dati
# ============================================================

def fields_to_input(sol, n_snapshots_use=1, target_size=None):
    """
    Converte una soluzione in input per la CNN.

    Se n_snapshots_use > 1 e ci sono snapshot temporali, usa gli ultimi
    N snapshot. Ogni snapshot contribuisce 2 canali (u, v).

    Ritorna: tensor (C, H, W) dove C = 2 * n_snapshots_use
    """
    if (n_snapshots_use > 1 and 'u_snapshots' in sol
            and sol['u_snapshots'] is not None):
        u_snaps = sol['u_snapshots']  # (T, H, W)
        v_snaps = sol['v_snapshots']
        T_total = u_snaps.shape[0]
        n_use = min(n_snapshots_use, T_total)
        # Ultimi n_use snapshot (piu' vicini allo stato stazionario)
        indices = np.linspace(T_total // 2, T_total - 1, n_use, dtype=int)
        channels = []
        for si in indices:
            channels.append(u_snaps[si].unsqueeze(0))  # (1, H, W)
            channels.append(v_snaps[si].unsqueeze(0))
        x = torch.cat(channels, dim=0)  # (2*n_use, H, W)
    else:
        # Solo stato finale
        u = sol['u']  # (H, W)
        v = sol['v']
        if u.dim() == 2:
            x = torch.stack([u, v], dim=0)  # (2, H, W)
        else:
            x = torch.stack([u, v], dim=0)

    # Resize se necessario
    if target_size is not None and x.shape[-1] != target_size:
        x = F_torch.interpolate(
            x.unsqueeze(0), size=(target_size, target_size),
            mode='bilinear', align_corners=False
        ).squeeze(0)

    return x


def build_dataset_tensors(dataset, n_snapshots_use=1, target_size=None,
                           augment=True):
    """
    Costruisce tensori (X, Y) per il training della CNN.

    X: (N, C, H, W) campi di input
    Y: (N, 2) parametri target (F, K)

    Se augment=True, applica rotazioni (4x) e flip (2x) = 8x augmentation.
    """
    X_list = []
    Y_list = []

    for sol in dataset:
        x = fields_to_input(sol, n_snapshots_use, target_size)
        y = torch.tensor([sol['F'], sol['K']], dtype=torch.float32)

        if augment:
            # 4 rotazioni x 2 flip = 8 augmentazioni
            for rot in range(4):
                x_rot = torch.rot90(x, rot, [1, 2])
                X_list.append(x_rot)
                Y_list.append(y)
                # Flip orizzontale
                X_list.append(x_rot.flip(2))
                Y_list.append(y)
        else:
            X_list.append(x)
            Y_list.append(y)

    X = torch.stack(X_list)  # (N_aug, C, H, W)
    Y = torch.stack(Y_list)  # (N_aug, 2)
    return X, Y


def generate_training_data(F_values, K_values, device_solver, N, n_steps, L,
                           n_snapshots=20):
    """Genera soluzioni numeriche con snapshot temporali."""
    dataset = []
    total = len(F_values) * len(K_values)
    save_every = max(1, n_steps // n_snapshots) if n_snapshots > 0 else 0
    idx = 0
    for Fv in F_values:
        for Kv in K_values:
            idx += 1
            print(f"  [{idx:3d}/{total}] F={Fv:.4f}, K={Kv:.4f} ...")
            sol = solve_gray_scott(F=Fv, K=Kv, Du=2e-5, Dv=1e-5,
                                   L=L, N=N, n_steps=n_steps,
                                   device=device_solver, seed=42 + idx,
                                   save_every=save_every)
            dataset.append(sol)
    return dataset


def generate_test_data(n_test, F_range, K_range, device_solver, N, n_steps, L,
                       seed=777, n_snapshots=20):
    """Genera campioni di test con (F, K) casuali."""
    rng = np.random.RandomState(seed)
    dataset = []
    save_every = max(1, n_steps // n_snapshots) if n_snapshots > 0 else 0
    for i in range(n_test):
        Fv = float(rng.uniform(F_range[0], F_range[1]))
        Kv = float(rng.uniform(K_range[0], K_range[1]))
        print(f"  [test {i+1}/{n_test}] F={Fv:.4f}, K={Kv:.4f} ...")
        sol = solve_gray_scott(F=Fv, K=Kv, Du=2e-5, Dv=1e-5,
                               L=L, N=N, n_steps=n_steps,
                               device=device_solver, seed=seed + i,
                               save_every=save_every)
        dataset.append(sol)
    return dataset


# ============================================================
# 3. Training
# ============================================================

def train_encoder(model, X_train, Y_train, device,
                  n_epochs=200, batch_size=32, lr=1e-3,
                  log_every=10, patience=30, min_epochs=50,
                  val_split=0.1):
    """
    Training della CNN encoder con validation split.

    X_train: (N, C, H, W) campi
    Y_train: (N, 2) parametri (F, K)
    """
    model.to(device)
    N_total = X_train.shape[0]

    # Validation split
    n_val = max(1, int(N_total * val_split))
    perm = torch.randperm(N_total)
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]

    X_tr = X_train[train_idx].to(device)
    Y_tr = Y_train[train_idx].to(device)
    X_val = X_train[val_idx].to(device)
    Y_val = Y_train[val_idx].to(device)

    n_train = X_tr.shape[0]
    print(f"  Training: {n_train} campioni, Validation: {n_val} campioni")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=n_epochs, eta_min=lr * 0.01)

    history = {'loss_train': [], 'loss_val': [], 'err_F': [], 'err_K': []}
    best_val_loss = float('inf')
    best_state = None
    best_epoch = 0
    epochs_without_improvement = 0
    t0 = time.time()

    for epoch in range(1, n_epochs + 1):
        model.train()

        # Shuffle
        perm_train = torch.randperm(n_train, device=device)
        epoch_loss = 0.0
        n_batches = 0

        for start in range(0, n_train, batch_size):
            idx = perm_train[start:start + batch_size]
            X_batch = X_tr[idx]
            Y_batch = Y_tr[idx]

            Y_pred = model(X_batch)
            loss = F_torch.mse_loss(Y_pred, Y_batch)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        scheduler.step()
        epoch_loss /= max(1, n_batches)

        # Validation
        model.eval()
        with torch.no_grad():
            Y_val_pred = model(X_val)
            val_loss = F_torch.mse_loss(Y_val_pred, Y_val).item()

            # Errori relativi medi su F e K
            F_err = torch.abs(Y_val_pred[:, 0] - Y_val[:, 0]) / (Y_val[:, 0] + 1e-12)
            K_err = torch.abs(Y_val_pred[:, 1] - Y_val[:, 1]) / (Y_val[:, 1] + 1e-12)
            mean_F_err = F_err.mean().item()
            mean_K_err = K_err.mean().item()

        history['loss_train'].append(epoch_loss)
        history['loss_val'].append(val_loss)
        history['err_F'].append(mean_F_err)
        history['err_K'].append(mean_K_err)

        # Track best
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epoch % log_every == 0 or epoch == 1:
            elapsed = time.time() - t0
            lr_now = optimizer.param_groups[0]['lr']
            print(f"  Epoch {epoch:4d}/{n_epochs} | "
                  f"train: {epoch_loss:.2e} val: {val_loss:.2e} | "
                  f"F_err: {mean_F_err:.2%} K_err: {mean_K_err:.2%} | "
                  f"lr: {lr_now:.1e} best@{best_epoch} | {elapsed:.1f}s")

        # Early stopping
        if epoch >= min_epochs and epochs_without_improvement >= patience:
            print(f"\n  EARLY STOPPING a epoch {epoch}: "
                  f"patience esaurita ({patience} epoche, best@{best_epoch})")
            break

    # Ripristina miglior modello
    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"  Ripristinato miglior modello da epoch {best_epoch} "
              f"(val_loss: {best_val_loss:.2e})")

    train_time = time.time() - t0
    print(f"  Training completato in {train_time:.1f}s")
    return history, train_time


# ============================================================
# 4. Valutazione
# ============================================================

def evaluate_test(model, test_dataset, device, n_snapshots_use=1,
                  target_size=None):
    """
    Valuta il modello su campioni di test.
    Per ogni campione, predice (F, K) e confronta con i valori veri.
    """
    model.eval()
    results = []

    for sol in test_dataset:
        x = fields_to_input(sol, n_snapshots_use, target_size)
        x = x.unsqueeze(0).to(device)  # (1, C, H, W)

        with torch.no_grad():
            pred = model(x).cpu().squeeze()

        F_pred = pred[0].item()
        K_pred = pred[1].item()
        F_true = sol['F']
        K_true = sol['K']

        results.append({
            'F_true': F_true, 'K_true': K_true,
            'F_pred': F_pred, 'K_pred': K_pred,
            'F_err': abs(F_pred - F_true) / (F_true + 1e-12),
            'K_err': abs(K_pred - K_true) / (K_true + 1e-12),
            'description': sol.get('description', ''),
        })

    return results


def benchmark_speed(model, test_dataset, device, solver_device, N, n_steps, L,
                    n_snapshots_use=1, target_size=None):
    """Confronta tempi: CNN encoder vs solver numerico."""
    model.eval()

    # CNN encoder
    times_encoder = []
    for sol in test_dataset:
        x = fields_to_input(sol, n_snapshots_use, target_size)
        x = x.unsqueeze(0).to(device)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        t0 = time.time()
        with torch.no_grad():
            _ = model(x)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        times_encoder.append(time.time() - t0)

    # Solver (per confronto)
    times_solver = []
    for sol in test_dataset:
        t0 = time.time()
        _ = solve_gray_scott(F=sol['F'], K=sol['K'], Du=2e-5, Dv=1e-5,
                             L=L, N=N, n_steps=n_steps,
                             device=solver_device, seed=999)
        if solver_device.type == 'cuda':
            torch.cuda.synchronize()
        times_solver.append(time.time() - t0)

    return times_encoder, times_solver


# ============================================================
# 5. Grafici
# ============================================================

def plot_training(history, save_dir):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    epochs = np.arange(1, len(history['loss_train']) + 1)

    ax = axes[0]
    ax.semilogy(epochs, history['loss_train'], label='Train loss', linewidth=1.5)
    ax.semilogy(epochs, history['loss_val'], label='Val loss', linewidth=1.5)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('MSE Loss')
    ax.set_title('Training: MSE su (F, K)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.plot(epochs, [e * 100 for e in history['err_F']],
            label='F errore %', linewidth=1.5)
    ax.plot(epochs, [e * 100 for e in history['err_K']],
            label='K errore %', linewidth=1.5)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Errore relativo (%)')
    ax.set_title('Errore relativo su parametri (validation)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fname = os.path.join(save_dir, 'parametric_training.png')
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"  Salvato: {fname}")


def plot_test_predictions(results, save_dir):
    """Scatter plot: predetto vs vero per F e K."""
    n = len(results)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # F
    ax = axes[0]
    F_true = [r['F_true'] for r in results]
    F_pred = [r['F_pred'] for r in results]
    ax.scatter(F_true, F_pred, s=60, c='steelblue', edgecolors='black', zorder=3)
    lims = [min(min(F_true), min(F_pred)) * 0.95,
            max(max(F_true), max(F_pred)) * 1.05]
    ax.plot(lims, lims, 'k--', alpha=0.5, label='Perfetto')
    ax.set_xlabel('F vero')
    ax.set_ylabel('F predetto')
    ax.set_title(f'Feed rate F (err medio: '
                 f'{np.mean([r["F_err"] for r in results]):.2%})')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # K
    ax = axes[1]
    K_true = [r['K_true'] for r in results]
    K_pred = [r['K_pred'] for r in results]
    ax.scatter(K_true, K_pred, s=60, c='coral', edgecolors='black', zorder=3)
    lims = [min(min(K_true), min(K_pred)) * 0.95,
            max(max(K_true), max(K_pred)) * 1.05]
    ax.plot(lims, lims, 'k--', alpha=0.5, label='Perfetto')
    ax.set_xlabel('K vero')
    ax.set_ylabel('K predetto')
    ax.set_title(f'Kill rate K (err medio: '
                 f'{np.mean([r["K_err"] for r in results]):.2%})')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fname = os.path.join(save_dir, 'parametric_test_predictions.png')
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"  Salvato: {fname}")


def plot_test_errors(results, save_dir):
    """Bar chart errori per campione di test."""
    n = len(results)
    x = np.arange(n)
    fig, ax = plt.subplots(figsize=(max(8, n * 1.5), 5))

    w = 0.35
    ax.bar(x - w / 2, [r['F_err'] * 100 for r in results], w,
           label='F errore %', color='steelblue')
    ax.bar(x + w / 2, [r['K_err'] * 100 for r in results], w,
           label='K errore %', color='coral')
    ax.set_xticks(x)
    ax.set_xticklabels([f"F={r['F_true']:.3f}\nK={r['K_true']:.3f}"
                         for r in results], fontsize=8)
    ax.set_ylabel('Errore relativo (%)')
    ax.set_title('Errore per campione di test')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    fname = os.path.join(save_dir, 'parametric_test_errors.png')
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"  Salvato: {fname}")


def plot_speed(times_encoder, times_solver, train_time, save_dir):
    """Confronto tempi."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ax = axes[0]
    methods = ['CNN\nEncoder', 'Solver\nnumerico']
    vals = [np.mean(times_encoder), np.mean(times_solver)]
    colors = ['#4CAF50', '#9E9E9E']
    bars = ax.bar(methods, vals, color=colors, edgecolor='black', alpha=0.85)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f'{val:.4f}s', ha='center', va='bottom', fontsize=11)
    ax.set_ylabel('Tempo per campione (s)')
    ax.set_title('Tempo di inferenza')
    ax.grid(True, alpha=0.3, axis='y')

    ax = axes[1]
    speedup = np.mean(times_solver) / (np.mean(times_encoder) + 1e-12)
    ax.bar(['Speedup'], [speedup], color='#FF9800', edgecolor='black', alpha=0.85)
    ax.text(0, speedup, f'{speedup:.0f}x', ha='center', va='bottom',
            fontsize=14, fontweight='bold')
    ax.set_ylabel('Speedup (solver / encoder)')
    ax.set_title(f'Accelerazione (train: {train_time:.0f}s)')
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    fname = os.path.join(save_dir, 'parametric_speed.png')
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"  Salvato: {fname}")


# ============================================================
# 6. Dataset extra (Latin Hypercube)
# ============================================================

def generate_extra_samples(n_extra, F_range, K_range, existing_FK,
                            device, N, n_steps, L, n_snapshots=20):
    """
    Genera campioni addizionali con (F,K) ben distribuiti nello spazio
    parametrico, evitando duplicati con il dataset esistente.
    """
    F_min, F_max = F_range
    K_min, K_max = K_range

    rng = np.random.RandomState(123)
    n_candidates = n_extra * 5

    F_strata = np.linspace(F_min, F_max, int(np.sqrt(n_candidates)) + 1)
    K_strata = np.linspace(K_min, K_max, int(np.sqrt(n_candidates)) + 1)

    candidates = []
    for i in range(len(F_strata) - 1):
        for j in range(len(K_strata) - 1):
            F_val = rng.uniform(F_strata[i], F_strata[i + 1])
            K_val = rng.uniform(K_strata[j], K_strata[j + 1])
            candidates.append((F_val, K_val))

    min_dist = 0.003
    filtered = []
    for Fv, Kv in candidates:
        too_close = False
        for Fe, Ke in existing_FK:
            dF = (Fv - Fe) / (F_max - F_min)
            dK = (Kv - Ke) / (K_max - K_min)
            if (dF ** 2 + dK ** 2) ** 0.5 < min_dist:
                too_close = True
                break
        if not too_close:
            filtered.append((Fv, Kv))

    if len(filtered) <= n_extra:
        selected = filtered
    else:
        selected = [filtered[0]]
        remaining = filtered[1:]
        while len(selected) < n_extra and remaining:
            best_dist = -1
            best_idx = 0
            for i, (Fv, Kv) in enumerate(remaining):
                min_d = float('inf')
                for Fs, Ks in selected:
                    d = ((Fv - Fs) / (F_max - F_min)) ** 2 + \
                        ((Kv - Ks) / (K_max - K_min)) ** 2
                    min_d = min(min_d, d)
                if min_d > best_dist:
                    best_dist = min_d
                    best_idx = i
            selected.append(remaining.pop(best_idx))

    save_every = max(1, n_steps // n_snapshots)
    dataset = []
    for i, (Fv, Kv) in enumerate(selected):
        print(f"  [extra {i+1}/{len(selected)}] F={Fv:.4f}, K={Kv:.4f} ...")
        sol = solve_gray_scott(F=Fv, K=Kv, Du=2e-5, Dv=1e-5,
                               L=L, N=N, n_steps=n_steps,
                               device=device, seed=500 + i,
                               save_every=save_every)
        sol['description'] = f'extra-{i}'
        dataset.append(sol)

    return dataset


# ============================================================
# 7. Main
# ============================================================

def parse_args():
    p = argparse.ArgumentParser(
        description='Parametric Inverse Encoder - Gray-Scott')
    p.add_argument('--device', type=str, default='auto')
    p.add_argument('--save_dir', type=str, default='results_parametric')
    p.add_argument('--dataset_path', type=str,
                   default='data/gray_scott_dataset.pt')

    # Solver (se dataset non trovato)
    p.add_argument('--N', type=int, default=64)
    p.add_argument('--n_solver_steps', type=int, default=30000)
    p.add_argument('--L', type=float, default=2.5)

    # Griglia (se no cache)
    p.add_argument('--n_train_F', type=int, default=8)
    p.add_argument('--n_train_K', type=int, default=8)
    p.add_argument('--F_min', type=float, default=0.015)
    p.add_argument('--F_max', type=float, default=0.055)
    p.add_argument('--K_min', type=float, default=0.040)
    p.add_argument('--K_max', type=float, default=0.065)

    # Test
    p.add_argument('--n_test', type=int, default=6)

    # Rete
    p.add_argument('--hidden_channels', type=int, default=64,
                   help='Canali base della CNN')
    p.add_argument('--n_res_blocks', type=int, default=4,
                   help='Numero di blocchi residuali')
    p.add_argument('--n_snapshots_use', type=int, default=5,
                   help='Snapshot temporali da usare come input (canali)')

    # Training
    p.add_argument('--n_epochs', type=int, default=200)
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--patience', type=int, default=30,
                   help='Early stopping patience (epoche)')
    p.add_argument('--min_epochs', type=int, default=50)

    # Dataset extra
    p.add_argument('--n_extra_samples', type=int, default=40)

    # Quick
    p.add_argument('--quick', action='store_true')

    return p.parse_args()


def get_device(s):
    if s == 'auto':
        if torch.cuda.is_available():
            d = torch.device('cuda')
            print(f"GPU: {torch.cuda.get_device_name(0)}")
        else:
            d = torch.device('cpu')
            print("GPU non disponibile, uso CPU")
    else:
        d = torch.device(s)
    return d


def load_or_generate_train_test(args, device):
    """Carica dataset base + extra, split stratificato."""
    extra_cache = os.path.join(os.path.dirname(args.dataset_path),
                                'parametric_extra_dataset.pt')

    if os.path.exists(args.dataset_path):
        print(f"  Caricamento dataset base da: {args.dataset_path}")
        full_dataset = load_dataset(args.dataset_path)
        print(f"  Dataset base: {len(full_dataset)} campioni")
    else:
        print(f"  Dataset non trovato, generazione al volo...")
        F_train = np.linspace(args.F_min, args.F_max, args.n_train_F).tolist()
        K_train = np.linspace(args.K_min, args.K_max, args.n_train_K).tolist()
        full_dataset = generate_training_data(
            F_train, K_train, device, args.N, args.n_solver_steps, args.L)

    # Campioni extra
    n_extra = args.n_extra_samples
    if n_extra > 0:
        if os.path.exists(extra_cache):
            print(f"  Caricamento campioni extra da: {extra_cache}")
            extra_data = torch.load(extra_cache, weights_only=False)
            extra_dataset = extra_data['dataset']
            if len(extra_dataset) >= n_extra:
                extra_dataset = extra_dataset[:n_extra]
                print(f"  Campioni extra caricati: {len(extra_dataset)}")
            else:
                extra_dataset = None
        else:
            extra_dataset = None

        if extra_dataset is None:
            print(f"\n  Generazione {n_extra} campioni extra...")
            existing_FK = [(sol['F'], sol['K']) for sol in full_dataset]
            N_grid = full_dataset[0]['N'] if full_dataset else args.N
            if full_dataset and 't_snapshots' in full_dataset[0]:
                t_final = float(full_dataset[0]['t_snapshots'][-1])
                dt = float(full_dataset[0].get('dt', 1.0))
                n_solver = int(t_final / dt)
            else:
                n_solver = args.n_solver_steps
            extra_dataset = generate_extra_samples(
                n_extra,
                (args.F_min, args.F_max),
                (args.K_min, args.K_max),
                existing_FK, device, N_grid, n_solver, args.L,
                n_snapshots=20)
            os.makedirs(os.path.dirname(extra_cache), exist_ok=True)
            torch.save({'dataset': extra_dataset}, extra_cache)
            print(f"  Salvato cache: {extra_cache}")

        full_dataset = full_dataset + extra_dataset
        print(f"  Dataset totale: {len(full_dataset)} campioni")

    # Split: test da gruppi grandi
    n_total = len(full_dataset)
    n_test_actual = min(args.n_test, max(2, n_total // 5))

    pattern_groups = {}
    for i, sol in enumerate(full_dataset):
        desc = sol.get('description', '')
        ptype = desc.split('-')[0] if desc else 'unknown'
        pattern_groups.setdefault(ptype, []).append(i)

    rng = np.random.RandomState(42)
    test_indices = set()
    large_groups = {k: v for k, v in pattern_groups.items() if len(v) >= 3}
    for ptype in sorted(large_groups.keys()):
        if len(test_indices) < n_test_actual:
            test_indices.add(rng.choice(large_groups[ptype]))

    if len(test_indices) < n_test_actual:
        remaining = list(set(range(n_total)) - test_indices)
        rng.shuffle(remaining)
        for idx in remaining:
            if len(test_indices) >= n_test_actual:
                break
            test_indices.add(idx)

    train_indices = sorted(set(range(n_total)) - test_indices)
    test_indices = sorted(test_indices)

    train_dataset = [full_dataset[i] for i in train_indices]
    test_dataset = [full_dataset[i] for i in test_indices]

    print(f"\n  Train: {len(train_dataset)}, Test: {len(test_dataset)}")
    for i, sol in zip(test_indices, test_dataset):
        print(f"    Test #{i}: F={sol['F']:.4f}, K={sol['K']:.4f} "
              f"({sol.get('description', '')})")

    return train_dataset, test_dataset


def main():
    args = parse_args()
    device = get_device(args.device)
    os.makedirs(args.save_dir, exist_ok=True)

    logger = TeeLogger(os.path.join(args.save_dir, 'log.txt'))
    sys.stdout = logger

    if args.quick:
        args.n_epochs = 80
        args.batch_size = 16
        args.n_extra_samples = 15
        args.hidden_channels = 48
        args.n_res_blocks = 3
        args.patience = 20
        args.min_epochs = 20
        print("\n*** QUICK MODE ***\n")

    F_range = (args.F_min, args.F_max)
    K_range = (args.K_min, args.K_max)

    # ==============================================================
    # FASE 1: Caricamento dati
    # ==============================================================
    print("=" * 60)
    print("  FASE 1: Caricamento dati")
    print("=" * 60)

    t0 = time.time()
    train_dataset, test_dataset = load_or_generate_train_test(args, device)
    print(f"  Completato in {time.time() - t0:.1f}s")

    # ==============================================================
    # FASE 2: Preparazione tensori e modello
    # ==============================================================
    print("\n" + "=" * 60)
    print("  FASE 2: Costruzione modello e dati")
    print("=" * 60)

    n_snap = args.n_snapshots_use
    in_channels = 2 * n_snap

    X_train, Y_train = build_dataset_tensors(
        train_dataset, n_snapshots_use=n_snap, augment=True)
    print(f"  Training tensors: X={X_train.shape}, Y={Y_train.shape}")
    print(f"  Input channels: {in_channels} (= 2 x {n_snap} snapshot)")
    print(f"  Augmentation: 8x (4 rotazioni x 2 flip)")
    print(f"  F range: [{Y_train[:, 0].min():.4f}, {Y_train[:, 0].max():.4f}]")
    print(f"  K range: [{Y_train[:, 1].min():.4f}, {Y_train[:, 1].max():.4f}]")

    model = ParametricInverseEncoder(
        in_channels=in_channels,
        hidden_channels=args.hidden_channels,
        n_res_blocks=args.n_res_blocks,
        F_range=F_range, K_range=K_range,
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Parametri rete: {n_params:,}")

    # ==============================================================
    # FASE 3: Training
    # ==============================================================
    print("\n" + "=" * 60)
    print("  FASE 3: Training Parametric Inverse Encoder")
    print("=" * 60)
    print(f"  Epochs: {args.n_epochs}, batch: {args.batch_size}, lr: {args.lr}")
    print(f"  Early stopping: patience={args.patience}, min_epochs={args.min_epochs}\n")

    history, train_time = train_encoder(
        model, X_train, Y_train, device,
        n_epochs=args.n_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        patience=args.patience,
        min_epochs=args.min_epochs,
    )

    # ==============================================================
    # FASE 4: Valutazione
    # ==============================================================
    print("\n" + "=" * 60)
    print("  FASE 4: Valutazione su parametri mai visti")
    print("=" * 60)

    # Diagnostica su training
    rng_diag = np.random.RandomState(99)
    valid_train = [sol for sol in train_dataset if sol['v'].std() > 0.01]
    n_diag = min(5, len(valid_train))
    diag_idx = rng_diag.choice(len(valid_train), n_diag, replace=False)
    train_diag = [valid_train[i] for i in diag_idx]

    print("\n  --- Diagnostica su campioni di TRAINING ---")
    train_results = evaluate_test(model, train_diag, device, n_snap)
    print(f"  {'#':<3} {'F_true':>7} {'K_true':>7} | "
          f"{'F_pred':>7} {'K_pred':>7} | {'F_err':>7} {'K_err':>7}")
    print("  " + "-" * 58)
    for i, r in enumerate(train_results):
        print(f"  {i:<3} {r['F_true']:>7.4f} {r['K_true']:>7.4f} | "
              f"{r['F_pred']:>7.4f} {r['K_pred']:>7.4f} | "
              f"{r['F_err']:>7.2%} {r['K_err']:>7.2%}")
    mean_train_F = np.mean([r['F_err'] for r in train_results])
    mean_train_K = np.mean([r['K_err'] for r in train_results])
    print(f"  Media train: F_err={mean_train_F:.2%}, K_err={mean_train_K:.2%}")

    # Test
    print("\n  --- Valutazione su TEST (mai visti) ---")
    test_results = evaluate_test(model, test_dataset, device, n_snap)
    print(f"  {'#':<3} {'F_true':>7} {'K_true':>7} | "
          f"{'F_pred':>7} {'K_pred':>7} | {'F_err':>7} {'K_err':>7} | desc")
    print("  " + "-" * 70)
    for i, r in enumerate(test_results):
        print(f"  {i:<3} {r['F_true']:>7.4f} {r['K_true']:>7.4f} | "
              f"{r['F_pred']:>7.4f} {r['K_pred']:>7.4f} | "
              f"{r['F_err']:>7.2%} {r['K_err']:>7.2%} | {r['description']}")
    mean_F = np.mean([r['F_err'] for r in test_results])
    mean_K = np.mean([r['K_err'] for r in test_results])
    print(f"\n  Media test: F_err={mean_F:.2%}, K_err={mean_K:.2%}")

    # ==============================================================
    # FASE 5: Benchmark velocita'
    # ==============================================================
    print("\n" + "=" * 60)
    print("  FASE 5: Benchmark velocita'")
    print("=" * 60)

    times_enc, times_solver = benchmark_speed(
        model, test_dataset, device, device,
        args.N, args.n_solver_steps, args.L,
        n_snapshots_use=n_snap)

    mean_enc = np.mean(times_enc)
    mean_solver = np.mean(times_solver)
    speedup = mean_solver / (mean_enc + 1e-12)
    print(f"  CNN Encoder:     {mean_enc:.4f}s per campione")
    print(f"  Solver numerico: {mean_solver:.2f}s per campione")
    print(f"  Speedup:         {speedup:.0f}x")
    print(f"  (Training:       {train_time:.1f}s)")

    # ==============================================================
    # FASE 6: Grafici
    # ==============================================================
    print("\n" + "=" * 60)
    print("  FASE 6: Generazione grafici")
    print("=" * 60)

    plot_training(history, args.save_dir)
    plot_test_predictions(test_results, args.save_dir)
    plot_test_errors(test_results, args.save_dir)
    plot_speed(times_enc, times_solver, train_time, args.save_dir)

    print(f"\n  Tutti i risultati in: {os.path.abspath(args.save_dir)}/")
    print(f"  Log: {os.path.join(os.path.abspath(args.save_dir), 'log.txt')}")
    print("  Done.\n")

    sys.stdout = logger.terminal
    logger.close()


if __name__ == '__main__':
    main()
