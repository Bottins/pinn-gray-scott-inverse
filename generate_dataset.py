"""
Generazione e salvataggio del dataset Gray-Scott su disco.

Genera soluzioni stazionarie con diverse coppie (F, K) e diverse
condizioni iniziali (macchie, strisce, labirinti) per coprire l'intero
spazio dei pattern di Turing del sistema Gray-Scott.

Il dataset viene salvato come file .pt (PyTorch) e ricaricato
dagli altri script senza dover rieseguire il solver.

Uso:
    python generate_dataset.py                    # dataset completo
    python generate_dataset.py --quick            # dataset ridotto per test
    python generate_dataset.py --output data/my_dataset.pt
"""

import argparse
import os
import sys
import time
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from gray_scott_solver import solve_gray_scott, INIT_MODES
from logger_utils import TeeLogger


# ============================================================
# Definizione del dataset espanso
# ============================================================

# Pattern a MACCHIE (spots): feed rate alto, kill rate medio-alto
SPOTS_PARAMS = [
    # (F, K, init_mode, descrizione)
    (0.0420, 0.0610, 'center_square', 'spots-mitosis'),
    (0.0400, 0.0650, 'center_square', 'spots-sparse'),
    (0.0380, 0.0620, 'random_seeds', 'spots-distributed'),
    (0.0350, 0.0630, 'random_seeds', 'spots-medium'),
    (0.0420, 0.0630, 'random_seeds', 'spots-dense'),
    (0.0440, 0.0610, 'noise', 'spots-noise-init'),
    (0.0390, 0.0640, 'center_square', 'spots-isolated'),
    (0.0410, 0.0600, 'random_seeds', 'spots-growing'),
]

# Pattern a STRISCE (stripes/worms): feed rate medio, kill rate medio
STRIPES_PARAMS = [
    (0.0300, 0.0550, 'center_square', 'stripes-worms'),
    (0.0340, 0.0580, 'stripes_h', 'stripes-horizontal'),
    (0.0340, 0.0580, 'stripes_v', 'stripes-vertical'),
    (0.0280, 0.0550, 'stripes_h', 'stripes-thin'),
    (0.0320, 0.0570, 'stripes_v', 'stripes-thick'),
    (0.0310, 0.0560, 'noise', 'stripes-from-noise'),
    (0.0290, 0.0540, 'center_square', 'stripes-long-worms'),
    (0.0350, 0.0590, 'stripes_h', 'stripes-mixed'),
]

# Pattern a LABIRINTO (maze-like): feed rate basso, kill rate medio
MAZE_PARAMS = [
    (0.0250, 0.0600, 'center_square', 'maze-classic'),
    (0.0220, 0.0580, 'noise', 'maze-from-noise'),
    (0.0260, 0.0560, 'ring', 'maze-ring-init'),
    (0.0240, 0.0590, 'random_seeds', 'maze-distributed'),
    (0.0230, 0.0570, 'center_square', 'maze-dense'),
    (0.0270, 0.0600, 'stripes_h', 'maze-stripe-init'),
]

# Pattern MISTI/TRANSIZIONE: zone di confine nello spazio parametrico
MIXED_PARAMS = [
    (0.0360, 0.0600, 'center_square', 'transition-spots-stripes'),
    (0.0280, 0.0600, 'noise', 'transition-maze-stripes'),
    (0.0450, 0.0620, 'random_seeds', 'transition-spots-uniform'),
    (0.0200, 0.0550, 'ring', 'coral-like'),
    (0.0500, 0.0650, 'center_square', 'near-uniform'),
    (0.0180, 0.0530, 'noise', 'complex-pattern'),
]

# Dataset completo
ALL_EXPERIMENTS = SPOTS_PARAMS + STRIPES_PARAMS + MAZE_PARAMS + MIXED_PARAMS

# Dataset ridotto per quick mode
QUICK_EXPERIMENTS = [
    (0.0420, 0.0610, 'center_square', 'spots-mitosis'),
    (0.0380, 0.0620, 'random_seeds', 'spots-distributed'),
    (0.0300, 0.0550, 'center_square', 'stripes-worms'),
    (0.0340, 0.0580, 'stripes_h', 'stripes-horizontal'),
    (0.0250, 0.0600, 'center_square', 'maze-classic'),
    (0.0220, 0.0580, 'noise', 'maze-from-noise'),
    (0.0360, 0.0600, 'center_square', 'transition-spots-stripes'),
    (0.0200, 0.0550, 'ring', 'coral-like'),
]


def parse_args():
    p = argparse.ArgumentParser(description='Genera e salva dataset Gray-Scott')
    p.add_argument('--device', type=str, default='auto')
    p.add_argument('--output', type=str, default='data/gray_scott_dataset.pt',
                   help='Percorso file di output (.pt)')
    p.add_argument('--N', type=int, default=128,
                   help='Punti griglia per lato')
    p.add_argument('--n_steps', type=int, default=60000,
                   help='Passi temporali del solver')
    p.add_argument('--L', type=float, default=2.5,
                   help='Lato dominio')
    p.add_argument('--quick', action='store_true',
                   help='Dataset ridotto per test rapido')
    p.add_argument('--n_snapshots', type=int, default=60,
                   help='Numero di snapshot temporali da salvare (0=solo finale)')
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


def generate_full_dataset(experiments, device, N, n_steps, L, n_snapshots=20):
    """Genera il dataset completo con diversi parametri e condizioni iniziali.

    Se n_snapshots > 0, salva snapshot temporali equidistribuiti durante la
    simulazione (utile per la PINN time-dependent).
    """
    dataset = []
    total = len(experiments)

    # Calcola save_every: salva snapshot equidistribuiti
    save_every = max(1, n_steps // n_snapshots) if n_snapshots > 0 else 0

    for i, (F_val, K_val, init_mode, desc) in enumerate(experiments):
        snap_info = f", {n_snapshots} snapshots" if n_snapshots > 0 else ""
        print(f"  [{i+1:3d}/{total}] F={F_val:.4f}, K={K_val:.4f}, "
              f"init={init_mode:<14s} ({desc}{snap_info})")
        t0 = time.time()
        sol = solve_gray_scott(
            F=F_val, K=K_val,
            Du=2e-5, Dv=1e-5,
            L=L, N=N, n_steps=n_steps,
            device=device,
            seed=42 + i * 7,  # seed diversi per ogni esperimento
            init_mode=init_mode,
            save_every=save_every,
        )
        sol['description'] = desc
        elapsed = time.time() - t0
        n_snap = len(sol.get('t_snapshots', []))
        snap_str = f", snapshots: {n_snap}" if n_snap > 0 else ""
        print(f"         completato in {elapsed:.1f}s  "
              f"(u: [{sol['u'].min():.3f}, {sol['u'].max():.3f}], "
              f"v: [{sol['v'].min():.3f}, {sol['v'].max():.3f}]{snap_str})")
        dataset.append(sol)

    return dataset


def save_dataset(dataset, path):
    """Salva il dataset su disco come file .pt."""
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)

    # Converte in un formato serializzabile pulito
    save_data = []
    for sol in dataset:
        entry = {
            'u': sol['u'],          # tensor (N, N) - stato finale
            'v': sol['v'],          # tensor (N, N) - stato finale
            'x': sol['x'],          # tensor (N,)
            'y': sol['y'],          # tensor (N,)
            'F': sol['F'],
            'K': sol['K'],
            'Du': sol['Du'],
            'Dv': sol['Dv'],
            'N': sol['N'],
            'L': sol['L'],
            'init_mode': sol.get('init_mode', 'center_square'),
            'description': sol.get('description', ''),
        }
        # Snapshot temporali (se presenti)
        if 'u_snapshots' in sol:
            entry['u_snapshots'] = sol['u_snapshots']  # (T, N, N)
            entry['v_snapshots'] = sol['v_snapshots']  # (T, N, N)
            entry['t_snapshots'] = sol['t_snapshots']  # (T,)
            entry['dt'] = sol['dt']
        save_data.append(entry)

    has_time = any('u_snapshots' in s for s in save_data)
    torch.save({
        'dataset': save_data,
        'n_samples': len(save_data),
        'has_temporal': has_time,
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
    }, path)
    print(f"\n  Dataset salvato: {path}")
    print(f"  Campioni: {len(save_data)}")
    print(f"  Dati temporali: {'SI' if has_time else 'NO'}")
    size_mb = os.path.getsize(path) / (1024 * 1024)
    print(f"  Dimensione: {size_mb:.1f} MB")


def load_dataset(path):
    """
    Carica il dataset dal disco.

    Ritorna
    -------
    lista di dict (stessa struttura di generate_dataset)
    """
    data = torch.load(path, weights_only=False)
    print(f"  Dataset caricato: {path}")
    print(f"  Campioni: {data['n_samples']}, generato il {data['timestamp']}")
    return data['dataset']


def plot_dataset_overview(dataset, save_path):
    """Genera un plot panoramico di tutti i pattern nel dataset."""
    n = len(dataset)
    n_cols = min(8, n)
    n_rows = (n + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3 * n_cols, 3 * n_rows))
    if n_rows == 1:
        axes = axes.reshape(1, -1)

    for i in range(n_rows * n_cols):
        ax = axes[i // n_cols, i % n_cols]
        if i < n:
            sol = dataset[i]
            L = sol['L']
            ax.imshow(sol['v'].numpy().T, origin='lower',
                      extent=[0, L, 0, L], cmap='viridis')
            desc = sol.get('description', '')
            ax.set_title(f"F={sol['F']:.3f} K={sol['K']:.3f}\n{desc}",
                         fontsize=7)
            ax.set_xticks([])
            ax.set_yticks([])
        else:
            ax.axis('off')

    fig.suptitle(f'Dataset Gray-Scott: {n} pattern', fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Plot panoramico salvato: {save_path}")


def main():
    args = parse_args()
    device = get_device(args.device)

    # Output directory
    out_dir = os.path.dirname(args.output) or '.'
    os.makedirs(out_dir, exist_ok=True)

    # Setup logging
    log_path = os.path.join(out_dir, 'log.txt')
    logger = TeeLogger(log_path)
    sys.stdout = logger

    if args.quick:
        experiments = QUICK_EXPERIMENTS
        args.N = 64
        args.n_steps = 10000
        args.n_snapshots = 10  # meno snapshot in quick mode
        print("\n*** QUICK MODE: dataset ridotto ***\n")
    else:
        experiments = ALL_EXPERIMENTS

    # Statistiche
    n_spots = sum(1 for _, _, _, d in experiments if 'spot' in d)
    n_stripes = sum(1 for _, _, _, d in experiments if 'stripe' in d)
    n_maze = sum(1 for _, _, _, d in experiments if 'maze' in d)
    n_other = len(experiments) - n_spots - n_stripes - n_maze

    print("=" * 60)
    print("  GENERAZIONE DATASET GRAY-SCOTT")
    print("=" * 60)
    print(f"  Campioni totali: {len(experiments)}")
    print(f"    - Macchie (spots):   {n_spots}")
    print(f"    - Strisce (stripes): {n_stripes}")
    print(f"    - Labirinti (maze):  {n_maze}")
    print(f"    - Misti/transizione: {n_other}")
    print(f"  Griglia: {args.N}x{args.N}")
    print(f"  Passi solver: {args.n_steps}")
    print(f"  Dominio: [0, {args.L}]^2")
    print()

    print(f"  Snapshot temporali: {args.n_snapshots}")
    print()

    t0 = time.time()
    dataset = generate_full_dataset(experiments, device, args.N, args.n_steps, args.L,
                                     n_snapshots=args.n_snapshots)
    total_time = time.time() - t0

    print(f"\n  Generazione completata in {total_time:.1f}s "
          f"({total_time/len(dataset):.1f}s per campione)")

    # Salva dataset
    save_dataset(dataset, args.output)

    # Plot panoramico
    plot_path = os.path.join(out_dir, 'dataset_overview.png')
    plot_dataset_overview(dataset, plot_path)

    # Riepilogo pattern per tipo
    print("\n" + "=" * 60)
    print("  RIEPILOGO DATASET")
    print("=" * 60)
    print(f"  {'#':<3} {'F':>7} {'K':>7} {'init_mode':<16} {'descrizione':<30} "
          f"{'u_range':>14} {'v_range':>14}")
    print("  " + "-" * 95)
    for i, sol in enumerate(dataset):
        u_min, u_max = sol['u'].min().item(), sol['u'].max().item()
        v_min, v_max = sol['v'].min().item(), sol['v'].max().item()
        print(f"  {i:<3} {sol['F']:>7.4f} {sol['K']:>7.4f} "
              f"{sol.get('init_mode', '?'):<16} "
              f"{sol.get('description', ''):<30} "
              f"[{u_min:.3f},{u_max:.3f}] [{v_min:.3f},{v_max:.3f}]")

    print(f"\n  File dataset: {os.path.abspath(args.output)}")
    print(f"  File log: {os.path.abspath(log_path)}")
    print("  Done.\n")

    sys.stdout = logger.terminal
    logger.close()


if __name__ == '__main__':
    main()
