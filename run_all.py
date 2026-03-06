"""
Orchestratore: esegue tutti i moduli in sequenza con budget di tempo.

Pipeline:
  1. Genera dataset (se non esiste)
  2. PINN Inverse (per-campione, con early stopping)
  3. Parametric PINN (meta-learning)
  4. Confronto CNN vs LSTM vs PINN

Uso:
    python run_all.py                       # default (~60-90 min su RTX4070)
    python run_all.py --quick               # test rapido (~5-10 min)
    python run_all.py --time_budget 3600    # budget 1 ora in secondi
    python run_all.py --skip_comparison     # salta CNN/LSTM comparison
"""

import argparse
import os
import sys
import time
import subprocess


def parse_args():
    p = argparse.ArgumentParser(description='Run All - Gray-Scott PINN Pipeline')
    p.add_argument('--quick', action='store_true',
                   help='Quick mode per tutti i moduli')
    p.add_argument('--time_budget', type=float, default=7200,
                   help='Budget di tempo totale in secondi (default: 7200 = 2h)')
    p.add_argument('--skip_comparison', action='store_true',
                   help='Salta il confronto CNN/LSTM')
    p.add_argument('--skip_parametric', action='store_true',
                   help='Salta la Parametric PINN')
    p.add_argument('--skip_inverse', action='store_true',
                   help='Salta la PINN Inverse')
    p.add_argument('--target_rel_error', type=float, default=0.02,
                   help='Target errore relativo per early stopping PINN inverse')
    p.add_argument('--n_epochs', type=int, default=10000,
                   help='Epoche massime per PINN inverse')
    p.add_argument('--max_samples', type=int, default=8,
                   help='Campioni massimi per PINN inverse')
    return p.parse_args()


def run_module(name, cmd, time_budget_remaining):
    """Esegue un modulo come subprocess con timeout."""
    print(f"\n{'='*60}")
    print(f"  MODULO: {name}")
    print(f"  Budget residuo: {time_budget_remaining:.0f}s "
          f"({time_budget_remaining/60:.1f} min)")
    print(f"  Comando: {' '.join(cmd)}")
    print(f"{'='*60}\n")

    if time_budget_remaining <= 60:
        print(f"  SKIPPED: budget tempo insufficiente (<60s)")
        return 0, True  # 0 secondi, skipped

    t0 = time.time()
    timeout = max(60, int(time_budget_remaining * 0.95))  # 95% del budget residuo

    try:
        result = subprocess.run(
            cmd,
            timeout=timeout,
            cwd=os.path.dirname(os.path.abspath(__file__)),
        )
        elapsed = time.time() - t0
        if result.returncode != 0:
            print(f"\n  ATTENZIONE: {name} terminato con errore "
                  f"(return code: {result.returncode})")
        else:
            print(f"\n  {name} completato in {elapsed:.1f}s "
                  f"({elapsed/60:.1f} min)")
        return elapsed, False
    except subprocess.TimeoutExpired:
        elapsed = time.time() - t0
        print(f"\n  TIMEOUT: {name} interrotto dopo {elapsed:.1f}s")
        return elapsed, True


def main():
    args = parse_args()
    t_global = time.time()
    budget = args.time_budget

    print("=" * 60)
    print("  GRAY-SCOTT PINN - PIPELINE COMPLETA")
    print("=" * 60)
    print(f"  Budget totale: {budget:.0f}s ({budget/60:.1f} min)")
    print(f"  Quick mode: {args.quick}")
    print(f"  Target rel error: {args.target_rel_error:.1%}")
    print()

    quick_flag = ['--quick'] if args.quick else []

    results = {}

    # ============================================================
    # 1. Genera dataset (se non esiste o se ha pochi snapshot)
    # ============================================================
    dataset_path = 'data/gray_scott_dataset.pt'
    need_regen = False
    if not os.path.exists(dataset_path):
        need_regen = True
        print(f"\n  Dataset non trovato: {dataset_path}")
    else:
        # Controlla se ha abbastanza snapshot temporali
        import torch
        data = torch.load(dataset_path, weights_only=False)
        ds = data['dataset']
        n_snaps = len(ds[0].get('t_snapshots', [])) if ds else 0
        if n_snaps < 40:
            need_regen = True
            print(f"\n  Dataset ha solo {n_snaps} snapshot (servono >=60), rigenerazione...")
        else:
            print(f"\n  Dataset gia' presente: {dataset_path} ({n_snaps} snapshot)")

    if need_regen:
        remaining = budget - (time.time() - t_global)
        elapsed, skipped = run_module(
            "Generazione Dataset",
            [sys.executable, 'generate_dataset.py'] + quick_flag,
            remaining,
        )
        results['dataset'] = {'time': elapsed, 'skipped': skipped}
    else:
        results['dataset'] = {'time': 0, 'skipped': False}

    # ============================================================
    # 2. PINN Inverse
    # ============================================================
    if not args.skip_inverse:
        remaining = budget - (time.time() - t_global)
        # Assegna al massimo 60% del budget residuo alla PINN inverse
        inverse_budget = min(remaining, budget * 0.6)

        cmd = [sys.executable, 'main.py',
               '--n_epochs', str(args.n_epochs),
               '--max_samples', str(args.max_samples),
               '--target_rel_error', str(args.target_rel_error),
               '--patience', '1000',
               '--min_epochs', '3000',
               ] + quick_flag

        elapsed, skipped = run_module(
            "PINN Inverse (per-campione)",
            cmd,
            inverse_budget,
        )
        results['inverse'] = {'time': elapsed, 'skipped': skipped}

    # ============================================================
    # 3. Parametric PINN
    # ============================================================
    if not args.skip_parametric:
        remaining = budget - (time.time() - t_global)
        cmd = [sys.executable, 'parametric_pinn.py'] + quick_flag

        elapsed, skipped = run_module(
            "Parametric PINN (meta-learning)",
            cmd,
            remaining * 0.8,  # 80% del rimanente
        )
        results['parametric'] = {'time': elapsed, 'skipped': skipped}

    # ============================================================
    # 4. Confronto CNN/LSTM
    # ============================================================
    if not args.skip_comparison:
        remaining = budget - (time.time() - t_global)
        cmd = [sys.executable, 'compare_models.py'] + quick_flag

        elapsed, skipped = run_module(
            "Confronto CNN vs LSTM vs PINN",
            cmd,
            remaining,
        )
        results['comparison'] = {'time': elapsed, 'skipped': skipped}

    # ============================================================
    # Riepilogo
    # ============================================================
    total_time = time.time() - t_global
    print("\n" + "=" * 60)
    print("  RIEPILOGO PIPELINE")
    print("=" * 60)
    for name, info in results.items():
        status = "SKIPPED" if info['skipped'] else f"{info['time']:.1f}s"
        print(f"  {name:<20s}: {status}")
    print(f"\n  Tempo totale: {total_time:.1f}s ({total_time/60:.1f} min)")
    print(f"  Budget: {budget:.0f}s, usato: {total_time/budget*100:.1f}%")
    print("  Done.\n")


if __name__ == '__main__':
    main()
