"""
Main: PINN per problema inverso Gray-Scott.

Pipeline:
  1. Carica dataset pre-generato da disco (o genera al volo se mancante)
  2. Per ogni soluzione, allena una PINN per recuperare F e K dal campo (u,v)
  3. Salva grafici di loss, evoluzione parametri e confronto campi
  4. Salva log.txt con tutti i risultati del terminale
  5. Riporta errori RELATIVI oltre che assoluti

Uso:
    python main.py                     # default: carica dataset da data/
    python main.py --n_epochs 10000    # piu' epoche
    python main.py --quick             # run rapido per test
    python main.py --dataset_path data/gray_scott_dataset.pt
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

from gray_scott_solver import generate_dataset
from train_inverse import train_pinn_inverse
from generate_dataset import load_dataset, QUICK_EXPERIMENTS, ALL_EXPERIMENTS
from logger_utils import (TeeLogger, relative_error,
                           print_error_table_header, print_error_table_row)


# Coppie (F, K) di fallback se non si usa il dataset pre-generato
DEFAULT_PARAM_PAIRS = [
    (0.0420, 0.0610),   # spots (mitosis)
    (0.0300, 0.0550),   # stripes / worms
    (0.0250, 0.0600),   # maze-like
    (0.0400, 0.0650),   # spots (sparse)
]


def parse_args():
    parser = argparse.ArgumentParser(description='PINN Inverse Gray-Scott')
    parser.add_argument('--device', type=str, default='auto',
                        help='Device: cuda, cpu, auto')
    parser.add_argument('--save_dir', type=str, default='results',
                        help='Cartella di output')
    parser.add_argument('--dataset_path', type=str,
                        default='data/gray_scott_dataset.pt',
                        help='Percorso dataset pre-generato (.pt)')

    # Solver (usato solo se il dataset non esiste)
    parser.add_argument('--N', type=int, default=128,
                        help='Punti griglia per lato')
    parser.add_argument('--n_steps', type=int, default=60000,
                        help='Passi temporali del solver numerico')
    parser.add_argument('--L', type=float, default=2.5,
                        help='Lato dominio')

    # PINN training
    parser.add_argument('--n_epochs', type=int, default=10000,
                        help='Epoche di training PINN')
    parser.add_argument('--lr_net', type=float, default=1e-3,
                        help='Learning rate rete')
    parser.add_argument('--lr_params', type=float, default=1e-3,
                        help='Learning rate per F, K')
    parser.add_argument('--lambda_data', type=float, default=1.0,
                        help='Peso loss dati')
    parser.add_argument('--lambda_pde', type=float, default=10.0,
                        help='Peso loss PDE (alto per bilanciare con data loss)')
    parser.add_argument('--n_data', type=int, default=0,
                        help='Punti dati (0 = tutti gli snapshot disponibili)')
    parser.add_argument('--n_colloc', type=int, default=4000,
                        help='Punti collocazione PDE')
    parser.add_argument('--hidden_dim', type=int, default=160,
                        help='Dimensione hidden layers')
    parser.add_argument('--n_hidden', type=int, default=6,
                        help='Numero hidden layers')
    parser.add_argument('--n_freq', type=int, default=10,
                        help='Numero frequenze Fourier')
    parser.add_argument('--warmup_epochs', type=int, default=1000,
                        help='Epoche di warmup (solo loss dati, senza PDE)')

    # Selezione campioni
    parser.add_argument('--max_samples', type=int, default=8,
                        help='Numero massimo di campioni dal dataset')

    # Early stopping
    parser.add_argument('--target_rel_error', type=float, default=0.02,
                        help='Errore relativo target per early stopping (default: 2%%)')
    parser.add_argument('--patience', type=int, default=1000,
                        help='Epoche senza miglioramento prima di fermarsi')
    parser.add_argument('--min_epochs', type=int, default=3000,
                        help='Epoche minime prima di attivare early stopping')

    # Quick mode per test
    parser.add_argument('--quick', action='store_true',
                        help='Modalita rapida (meno steps, griglia piccola)')

    return parser.parse_args()


def get_device(device_str: str) -> torch.device:
    if device_str == 'auto':
        if torch.cuda.is_available():
            dev = torch.device('cuda')
            print(f"GPU trovata: {torch.cuda.get_device_name(0)}")
        else:
            dev = torch.device('cpu')
            print("GPU non disponibile, uso CPU")
    else:
        dev = torch.device(device_str)
    return dev


def load_or_generate_dataset(args, device):
    """Carica dataset da disco se esiste, altrimenti genera al volo."""
    if os.path.exists(args.dataset_path):
        print(f"  Caricamento dataset da: {args.dataset_path}")
        dataset = load_dataset(args.dataset_path)

        # Controlla se il dataset ha dati temporali
        has_time = any('u_snapshots' in s for s in dataset)
        if has_time:
            n_snaps = len(dataset[0].get('t_snapshots', []))
            print(f"  Dataset TIME-DEPENDENT: {n_snaps} snapshot temporali per campione")
        else:
            print(f"  Dataset STAZIONARIO (senza snapshot temporali)")
            print(f"  Per usare la PINN time-dependent, rigenera il dataset con:")
            print(f"    python generate_dataset.py --n_snapshots 20")

        # Limita al numero di campioni richiesto
        if len(dataset) > args.max_samples:
            dataset = dataset[:args.max_samples]
            print(f"  Selezionati {args.max_samples} campioni dal dataset")
        return dataset
    else:
        print(f"  Dataset non trovato in {args.dataset_path}")
        print(f"  Generazione al volo con parametri default...")
        print(f"  (Esegui 'python generate_dataset.py' per generare e salvare il dataset)")
        return generate_dataset(
            DEFAULT_PARAM_PAIRS,
            device=device,
            N=args.N,
            n_steps=args.n_steps,
            L=args.L,
        )


def main():
    args = parse_args()
    device = get_device(args.device)
    os.makedirs(args.save_dir, exist_ok=True)

    # Setup logging: duplica output su file
    logger = TeeLogger(os.path.join(args.save_dir, 'log.txt'))
    sys.stdout = logger

    # Quick mode: riduce tutto per test rapido
    if args.quick:
        args.N = 64
        args.n_steps = 10000
        args.n_epochs = 2000
        args.n_data = 1000
        args.n_colloc = 1000
        args.warmup_epochs = 500
        args.max_samples = 4
        print("\n*** QUICK MODE: parametri ridotti per test rapido ***\n")

    # ============================================================
    # 1. Caricamento/generazione dati
    # ============================================================
    print("=" * 60)
    print("  FASE 1: Caricamento dataset Gray-Scott")
    print("=" * 60)
    t0 = time.time()
    dataset = load_or_generate_dataset(args, device)
    t_gen = time.time() - t0
    print(f"\n  Dataset pronto in {t_gen:.1f}s ({len(dataset)} campioni)\n")

    # Salva pattern generati in un unico plot
    _plot_dataset(dataset, args.save_dir)

    # ============================================================
    # 2. PINN Inverse per ogni campione
    # ============================================================
    print("=" * 60)
    print("  FASE 2: Training PINN per problema inverso")
    print("=" * 60)

    results = []
    for i, sol in enumerate(dataset):
        # Inizializza F, K con valori perturbati (per simulare il caso reale)
        rng = np.random.RandomState(123 + i)
        F_init = sol['F'] + rng.uniform(-0.015, 0.015)
        K_init = sol['K'] + rng.uniform(-0.015, 0.015)
        F_init = max(F_init, 0.005)
        K_init = max(K_init, 0.005)

        desc = sol.get('description', '')
        tag = f"sample_{i}_F{sol['F']:.4f}_K{sol['K']:.4f}"

        print(f"\n  --- Campione {i}: {desc} ---")

        res = train_pinn_inverse(
            solution=sol,
            device=device,
            n_epochs=args.n_epochs,
            lr_net=args.lr_net,
            lr_params=args.lr_params,
            lambda_data=args.lambda_data,
            lambda_pde=args.lambda_pde,
            n_data=args.n_data,
            n_colloc=args.n_colloc,
            F_init=F_init,
            K_init=K_init,
            hidden_dim=args.hidden_dim,
            n_hidden=args.n_hidden,
            n_freq=args.n_freq,
            save_dir=args.save_dir,
            tag=tag,
            warmup_epochs=args.warmup_epochs,
            target_rel_error=args.target_rel_error,
            patience=args.patience,
            min_epochs=args.min_epochs,
        )
        results.append(res)

    # ============================================================
    # 3. Riepilogo
    # ============================================================
    print("\n" + "=" * 60)
    print("  RIEPILOGO RISULTATI (errori assoluti E relativi)")
    print("=" * 60)
    print_error_table_header()
    for i, r in enumerate(results):
        print_error_table_row(i, r['F_true'], r['F_pred'],
                              r['K_true'], r['K_pred'])

    # Medie
    mean_rel_F = np.mean([r['rel_F'] for r in results])
    mean_rel_K = np.mean([r['rel_K'] for r in results])
    mean_abs_F = np.mean([r['err_F'] for r in results])
    mean_abs_K = np.mean([r['err_K'] for r in results])
    n_early = sum(1 for r in results if r.get('stopped_early', False))
    mean_epochs = np.mean([r.get('epoch_stopped', args.n_epochs) for r in results])
    mode = results[0].get('mode', 'STAZIONARIO') if results else '?'
    print(f"\n  MEDIE (modalita': {mode}):")
    print(f"    F: err_abs_medio = {mean_abs_F:.2e}, err_rel_medio = {mean_rel_F:.2%}")
    print(f"    K: err_abs_medio = {mean_abs_K:.2e}, err_rel_medio = {mean_rel_K:.2%}")
    print(f"    Early stopped: {n_early}/{len(results)} campioni")
    print(f"    Epoche medie: {mean_epochs:.0f}/{args.n_epochs}")

    # Plot riepilogativo errori
    _plot_summary(results, args.save_dir)

    print(f"\n  Tutti i risultati salvati in: {os.path.abspath(args.save_dir)}/")
    print(f"  Log salvato in: {os.path.join(os.path.abspath(args.save_dir), 'log.txt')}")
    print("  Done.\n")

    sys.stdout = logger.terminal
    logger.close()


def _plot_dataset(dataset, save_dir):
    """Plotta tutti i pattern generati in un'unica figura."""
    n = len(dataset)
    fig, axes = plt.subplots(2, n, figsize=(5 * n, 9))
    if n == 1:
        axes = axes.reshape(2, 1)

    for i, sol in enumerate(dataset):
        L = sol['L']
        extent = [0, L, 0, L]
        desc = sol.get('description', '')

        im0 = axes[0, i].imshow(sol['u'].numpy().T, origin='lower',
                                extent=extent, cmap='viridis')
        axes[0, i].set_title(f"u  F={sol['F']:.4f} K={sol['K']:.4f}\n{desc}",
                             fontsize=8)
        plt.colorbar(im0, ax=axes[0, i], fraction=0.046)

        im1 = axes[1, i].imshow(sol['v'].numpy().T, origin='lower',
                                extent=extent, cmap='viridis')
        axes[1, i].set_title(f"v  F={sol['F']:.4f} K={sol['K']:.4f}\n{desc}",
                             fontsize=8)
        plt.colorbar(im1, ax=axes[1, i], fraction=0.046)

    fig.suptitle('Gray-Scott: Pattern stazionari dal dataset', fontsize=14)
    plt.tight_layout()
    fname = os.path.join(save_dir, 'dataset_patterns.png')
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"  Plot dataset salvato: {fname}")


def _plot_summary(results, save_dir):
    """Plotta il riepilogo degli errori su F e K (assoluti e relativi)."""
    n = len(results)
    indices = np.arange(n)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Errori assoluti
    ax = axes[0]
    err_F = [r['err_F'] for r in results]
    err_K = [r['err_K'] for r in results]
    labels = [f"F={r['F_true']:.3f}\nK={r['K_true']:.3f}" for r in results]
    width = 0.35
    ax.bar(indices - width / 2, err_F, width, label='|err_F|', color='steelblue')
    ax.bar(indices + width / 2, err_K, width, label='|err_K|', color='coral')
    ax.set_xticks(indices)
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel('Errore assoluto')
    ax.set_title('Errore assoluto nella stima di F, K')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    # Errori relativi
    ax = axes[1]
    rel_F = [r['rel_F'] * 100 for r in results]  # in percentuale
    rel_K = [r['rel_K'] * 100 for r in results]
    ax.bar(indices - width / 2, rel_F, width, label='rel_F %', color='steelblue')
    ax.bar(indices + width / 2, rel_K, width, label='rel_K %', color='coral')
    ax.set_xticks(indices)
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel('Errore relativo (%)')
    ax.set_title('Errore RELATIVO nella stima di F, K')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    fname = os.path.join(save_dir, 'summary_errors.png')
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"  Plot riepilogo salvato: {fname}")


if __name__ == '__main__':
    main()
