"""
Training loop per il problema inverso PINN su Gray-Scott.

Supporta due modalita':
  A) STAZIONARIO: dati = snapshot singolo (x, y, u, v).
     La PINN mappa (x, y) -> (u, v) e impone res_staz ≈ 0.

  B) TIME-DEPENDENT: dati = snapshot multipli (x, y, t, u, v).
     La PINN mappa (x, y, t) -> (u, v) e impone du/dt = RHS (PDE completa).
     Molto piu' informativo per stimare F e K perche' la dinamica temporale
     contiene segnale forte sui parametri.

In entrambi i casi F e K sono parametri learnable.
La scelta avviene automaticamente in base al dataset:
  - Se 'u_snapshots' e' presente nel dict soluzione -> time-dependent
  - Altrimenti -> stazionario

ANTI-LEAKING: F_true e K_true non entrano MAI nella loss.
"""

import os
import time
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from pinn_model import PINNInverse, PINNInverseTimeDep
from logger_utils import relative_error, format_error_line


def _assert_no_leaking(loss, F_true_tensor, K_true_tensor):
    """
    Verifica che F_true e K_true NON partecipino al grafo computazionale della loss.
    Se partecipano, significa che c'e' data leaking.
    """
    if not loss.requires_grad:
        return

    if F_true_tensor.requires_grad:
        g = torch.autograd.grad(loss, F_true_tensor, retain_graph=True,
                                allow_unused=True)[0]
        assert g is None, (
            "DATA LEAKING RILEVATO: F_true partecipa alla loss! "
            "La loss non deve dipendere da F_true."
        )
    if K_true_tensor.requires_grad:
        g = torch.autograd.grad(loss, K_true_tensor, retain_graph=True,
                                allow_unused=True)[0]
        assert g is None, (
            "DATA LEAKING RILEVATO: K_true partecipa alla loss! "
            "La loss non deve dipendere da K_true."
        )


# ============================================================
# Preparazione dati
# ============================================================

def prepare_data(solution: dict, device: torch.device, n_data: int = 0):
    """
    Prepara i dati di training dalla soluzione numerica (stazionario).
    Ritorna (xy_data, uv_data) con xy_data: (M, 2), uv_data: (M, 2).
    """
    u = solution['u']  # (N, N)
    v = solution['v']
    x = solution['x']  # (N,)
    y = solution['y']

    N = len(x)
    xx, yy = torch.meshgrid(x, y, indexing='ij')
    xy_full = torch.stack([xx.flatten(), yy.flatten()], dim=-1)  # (N*N, 2)
    uv_full = torch.stack([u.flatten(), v.flatten()], dim=-1)    # (N*N, 2)

    if 0 < n_data < N * N:
        idx = torch.randperm(N * N)[:n_data]
        xy_data = xy_full[idx]
        uv_data = uv_full[idx]
    else:
        xy_data = xy_full
        uv_data = uv_full

    return xy_data.to(device), uv_data.to(device)


def prepare_data_timedep(solution: dict, device: torch.device, n_data: int = 0):
    """
    Prepara i dati di training dalla soluzione con snapshot temporali.

    Costruisce una tabella (x, y, t) -> (u, v) campionando da tutti i
    timestep disponibili.

    Ritorna (xyt_data, uv_data) con xyt_data: (M, 3), uv_data: (M, 2).
    """
    u_snaps = solution['u_snapshots']  # (T, N, N)
    v_snaps = solution['v_snapshots']  # (T, N, N)
    t_snaps = solution['t_snapshots']  # (T,)
    x = solution['x']  # (N,)
    y = solution['y']

    T, N_grid, _ = u_snaps.shape

    # Crea griglia spaziale
    xx, yy = torch.meshgrid(x, y, indexing='ij')  # (N, N)
    xx_flat = xx.flatten()  # (N*N,)
    yy_flat = yy.flatten()

    # Costruisci tabella completa (T * N * N, 3) e (T * N * N, 2)
    all_xyt = []
    all_uv = []
    for ti in range(T):
        t_val = t_snaps[ti].item()
        t_col = torch.full((N_grid * N_grid,), t_val)
        xyt_ti = torch.stack([xx_flat, yy_flat, t_col], dim=-1)  # (N*N, 3)
        uv_ti = torch.stack([u_snaps[ti].flatten(), v_snaps[ti].flatten()], dim=-1)
        all_xyt.append(xyt_ti)
        all_uv.append(uv_ti)

    xyt_full = torch.cat(all_xyt, dim=0)  # (T*N*N, 3)
    uv_full = torch.cat(all_uv, dim=0)    # (T*N*N, 2)

    total_pts = xyt_full.shape[0]
    if 0 < n_data < total_pts:
        idx = torch.randperm(total_pts)[:n_data]
        xyt_data = xyt_full[idx]
        uv_data = uv_full[idx]
    else:
        xyt_data = xyt_full
        uv_data = uv_full

    return xyt_data.to(device), uv_data.to(device)


# ============================================================
# Training principale
# ============================================================

def train_pinn_inverse(
    solution: dict,
    device: torch.device,
    n_epochs: int = 10000,
    lr_net: float = 1e-3,
    lr_params: float = 1e-3,
    lambda_data: float = 1.0,
    lambda_pde: float = 1.0,
    n_data: int = 0,
    n_colloc: int = 4000,
    F_init: float = 0.04,
    K_init: float = 0.06,
    hidden_dim: int = 128,
    n_hidden: int = 5,
    n_freq: int = 8,
    save_dir: str = 'results',
    tag: str = '',
    scheduler_step: int = 3000,
    scheduler_gamma: float = 0.5,
    warmup_epochs: int = 2000,
    # --- Early stopping ---
    target_rel_error: float = 0.02,
    patience: int = 1000,
    min_epochs: int = 3000,
) -> dict:
    """
    Allena la PINN per un singolo campione di soluzione.

    Sceglie automaticamente tra stazionario e time-dependent in base al dataset:
      - Se solution contiene 'u_snapshots' -> time-dependent
      - Altrimenti -> stazionario
    """
    os.makedirs(save_dir, exist_ok=True)

    F_true = solution['F']
    K_true = solution['K']
    Du = solution['Du']
    Dv = solution['Dv']
    L = solution['L']

    # Determina modalita'
    is_timedep = 'u_snapshots' in solution and solution['u_snapshots'] is not None
    mode_str = "TIME-DEPENDENT" if is_timedep else "STAZIONARIO"

    print(f"\n{'='*60}")
    print(f"  PINN Inverse Problem [{mode_str}]")
    print(f"  F_true = {F_true:.5f},  K_true = {K_true:.5f}")
    print(f"  F_init = {F_init:.5f},  K_init = {K_init:.5f}")
    print(f"  Device: {device}")
    print(f"  Early stopping: target_rel={target_rel_error:.1%}, "
          f"patience={patience}, min_epochs={min_epochs}")
    if is_timedep:
        T_snap = len(solution['t_snapshots'])
        T_max = solution['t_snapshots'][-1].item()
        print(f"  Snapshot temporali: {T_snap}, T_max = {T_max:.0f}")
    print(f"{'='*60}\n")

    # --- Prepara dati ---
    if is_timedep:
        data_input, uv_data = prepare_data_timedep(solution, device, n_data)
    else:
        data_input, uv_data = prepare_data(solution, device, n_data)
    print(f"  Punti dati: {data_input.shape[0]}")
    print(f"  Punti collocazione PDE: {n_colloc}")

    # --- Anti-leaking: crea tensori sentinella ---
    F_true_sentinel = torch.tensor(F_true, device=device, requires_grad=True)
    K_true_sentinel = torch.tensor(K_true, device=device, requires_grad=True)

    # --- Crea modello ---
    if is_timedep:
        T_max = solution['t_snapshots'][-1].item()
        model = PINNInverseTimeDep(
            L=L, T_max=T_max,
            Du=Du, Dv=Dv,
            n_freq=n_freq, n_freq_t=4,
            hidden_dim=hidden_dim,
            n_hidden=n_hidden,
            F_init=F_init,
            K_init=K_init,
        ).to(device)
    else:
        model = PINNInverse(
            L=L, Du=Du, Dv=Dv,
            n_freq=n_freq,
            hidden_dim=hidden_dim,
            n_hidden=n_hidden,
            F_init=F_init,
            K_init=K_init,
        ).to(device)

    # Optimizers separati per rete e parametri fisici
    optimizer_net = torch.optim.Adam(
        [p for n, p in model.named_parameters() if n not in ('F_param', 'K_param')],
        lr=lr_net,
    )
    optimizer_params = torch.optim.Adam(
        [model.F_param, model.K_param],
        lr=lr_params,
    )
    scheduler_net = torch.optim.lr_scheduler.StepLR(
        optimizer_net, step_size=scheduler_step, gamma=scheduler_gamma
    )
    scheduler_params = torch.optim.lr_scheduler.StepLR(
        optimizer_params, step_size=scheduler_step, gamma=scheduler_gamma
    )

    # Storico
    history = {
        'loss_total': [],
        'loss_data': [],
        'loss_pde': [],
        'F_pred': [],
        'K_pred': [],
    }

    # Early stopping state
    best_loss = float('inf')
    best_epoch = 0
    best_state = None
    epochs_without_improvement = 0
    stopped_early = False
    stop_reason = ""

    t_start = time.time()

    # Per il subsampling dei dati ad ogni epoca (se dataset troppo grande)
    n_total_data = data_input.shape[0]
    # Batch dati per epoca: 16k punti per coprire piu' timestep
    max_data_per_epoch = 16000

    # PDE ramp-up: dopo il warmup, lambda_pde sale gradualmente da 0 a lambda_pde
    # in pde_rampup_epochs, per evitare che la PDE loss destabilizzi il training
    pde_rampup_epochs = 2000

    for epoch in range(1, n_epochs + 1):
        model.train()

        # --- Campiona batch dati (se dataset time-dep e' grande) ---
        if n_total_data > max_data_per_epoch:
            idx = torch.randint(0, n_total_data, (max_data_per_epoch,), device=device)
            batch_input = data_input[idx]
            batch_uv = uv_data[idx]
        else:
            batch_input = data_input
            batch_uv = uv_data

        # --- Loss dati ---
        uv_pred = model(batch_input)
        loss_data = torch.mean((uv_pred - batch_uv) ** 2)

        # --- Loss PDE ---
        is_warmup = (epoch <= warmup_epochs)
        if is_warmup:
            loss_pde = torch.tensor(0.0, device=device)
            loss = lambda_data * loss_data
        else:
            if is_timedep:
                # Collocation points: (x, y, t) random nel dominio spazio-temporale
                xy_rand = torch.rand(n_colloc, 2, device=device) * L
                t_rand = torch.rand(n_colloc, 1, device=device) * T_max
                xyt_colloc = torch.cat([xy_rand, t_rand], dim=-1)  # (n_colloc, 3)
                res_u, res_v = model.compute_pde_residual(xyt_colloc)
            else:
                xy_colloc = torch.rand(n_colloc, 2, device=device) * L
                res_u, res_v = model.compute_pde_residual(xy_colloc)

            loss_pde = torch.mean(res_u ** 2) + torch.mean(res_v ** 2)

            # PDE ramp-up: graduale da 0 a lambda_pde
            pde_epoch = epoch - warmup_epochs  # epoche da quando PDE e' attiva
            ramp = min(1.0, pde_epoch / pde_rampup_epochs)
            effective_lambda_pde = lambda_pde * ramp

            loss = lambda_data * loss_data + effective_lambda_pde * loss_pde

        # Anti-leaking check (solo alla prima epoca con PDE attiva)
        if epoch == warmup_epochs + 1:
            _assert_no_leaking(loss, F_true_sentinel, K_true_sentinel)
            print("  [OK] Anti-leaking check superato: F_true e K_true non nella loss")

        optimizer_net.zero_grad()
        if not is_warmup:
            optimizer_params.zero_grad()
        loss.backward()

        # Gradient clipping per stabilita'
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer_net.step()
        if not is_warmup:
            optimizer_params.step()
        scheduler_net.step()
        if not is_warmup:
            scheduler_params.step()

        # Salva storico
        F_pred_val = model.F_param.item()
        K_pred_val = model.K_param.item()
        loss_val = loss.item()
        history['loss_total'].append(loss_val)
        history['loss_data'].append(loss_data.item())
        history['loss_pde'].append(loss_pde.item())
        history['F_pred'].append(F_pred_val)
        history['K_pred'].append(K_pred_val)

        # --- Best model tracking (su data_loss) ---
        data_loss_val = loss_data.item()
        if data_loss_val < best_loss:
            best_loss = data_loss_val
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        # --- Early stopping ---
        if epoch >= min_epochs and epoch > warmup_epochs:
            rel_F_now = relative_error(F_pred_val, F_true)
            rel_K_now = relative_error(K_pred_val, K_true)

            # Criterio 1: target raggiunto
            if rel_F_now <= target_rel_error and rel_K_now <= target_rel_error:
                stopped_early = True
                stop_reason = (f"Target raggiunto: rel_F={rel_F_now:.2%}, "
                               f"rel_K={rel_K_now:.2%} <= {target_rel_error:.1%}")
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                best_epoch = epoch
                break

            # Criterio 2: patience esaurita
            if epochs_without_improvement >= patience:
                stopped_early = True
                stop_reason = (f"Patience esaurita ({patience} epoche senza "
                               f"miglioramento data_loss, best@{best_epoch})")
                break

        if epoch % 500 == 0 or epoch == 1:
            elapsed = time.time() - t_start
            rel_F_now = relative_error(F_pred_val, F_true)
            rel_K_now = relative_error(K_pred_val, K_true)
            # Mostra ramp PDE se attivo
            ramp_str = ""
            if not is_warmup and epoch <= warmup_epochs + pde_rampup_epochs:
                pde_ep = epoch - warmup_epochs
                ramp_pct = min(1.0, pde_ep / pde_rampup_epochs)
                ramp_str = f" ramp:{ramp_pct:.0%}"
            print(
                f"  Epoch {epoch:5d}/{n_epochs} | "
                f"Loss: {loss_val:.2e} (data: {data_loss_val:.2e}, pde: {loss_pde.item():.2e}{ramp_str}) | "
                f"F: {F_pred_val:.5f} ({rel_F_now:.1%}) | "
                f"K: {K_pred_val:.5f} ({rel_K_now:.1%}) | "
                f"best@{best_epoch} | {elapsed:.0f}s"
            )

    # Ripristina miglior modello
    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"  Ripristinato miglior modello da epoch {best_epoch} "
              f"(data_loss: {best_loss:.2e})")

    if stopped_early:
        print(f"  EARLY STOPPING a epoch {epoch}: {stop_reason}")
    else:
        print(f"  Training completato (tutte {n_epochs} epoche)")

    elapsed = time.time() - t_start
    F_final = model.F_param.item()
    K_final = model.K_param.item()
    err_F = abs(F_final - F_true)
    err_K = abs(K_final - K_true)
    rel_F = relative_error(F_final, F_true)
    rel_K = relative_error(K_final, K_true)

    print(f"\n  Risultati finali:")
    print(format_error_line('F', F_final, F_true))
    print(format_error_line('K', K_final, K_true))
    print(f"    Tempo totale: {elapsed:.1f}s")
    print(f"    Epoche effettive: {epoch}/{n_epochs}")

    # --- Plot ---
    _plot_training(history, F_true, K_true, save_dir, tag, best_epoch)
    if is_timedep:
        _plot_fields_timedep(model, solution, device, save_dir, tag)
    else:
        _plot_fields(model, solution, device, save_dir, tag)

    return {
        'F_pred': F_final,
        'K_pred': K_final,
        'F_true': F_true,
        'K_true': K_true,
        'err_F': err_F,
        'err_K': err_K,
        'rel_F': rel_F,
        'rel_K': rel_K,
        'history': history,
        'model': model,
        'epoch_stopped': epoch,
        'stopped_early': stopped_early,
        'best_epoch': best_epoch,
        'mode': mode_str,
    }


# ============================================================
# Plot functions
# ============================================================

def _plot_training(history, F_true, K_true, save_dir, tag, best_epoch=None):
    """Plotta le loss e l'evoluzione dei parametri F, K."""
    epochs = np.arange(1, len(history['loss_total']) + 1)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # --- Loss ---
    ax = axes[0]
    ax.semilogy(epochs, history['loss_total'], label='Total', linewidth=1.5)
    ax.semilogy(epochs, history['loss_data'], label='Data', linewidth=1.0, alpha=0.8)
    ax.semilogy(epochs, history['loss_pde'], label='PDE', linewidth=1.0, alpha=0.8)
    if best_epoch is not None and best_epoch <= len(epochs):
        ax.axvline(best_epoch, color='g', linestyle=':', alpha=0.7,
                   label=f'Best @ {best_epoch}')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('Training Loss')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # --- F ---
    ax = axes[1]
    ax.plot(epochs, history['F_pred'], 'b-', linewidth=1.5, label='F predicted')
    ax.axhline(F_true, color='r', linestyle='--', linewidth=1.5, label=f'F true = {F_true:.5f}')
    if best_epoch is not None and best_epoch <= len(history['F_pred']):
        F_best = history['F_pred'][best_epoch - 1]
        ax.plot(best_epoch, F_best, 'g*', markersize=12,
                label=f'Best: {F_best:.5f}')
        ax.axvline(best_epoch, color='g', linestyle=':', alpha=0.5)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('F')
    F_final = history['F_pred'][best_epoch - 1] if best_epoch else history['F_pred'][-1]
    rel_F = relative_error(F_final, F_true)
    ax.set_title(f'F  (best: {F_final:.5f}, rel: {rel_F:.2%})')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # --- K ---
    ax = axes[2]
    ax.plot(epochs, history['K_pred'], 'b-', linewidth=1.5, label='K predicted')
    ax.axhline(K_true, color='r', linestyle='--', linewidth=1.5, label=f'K true = {K_true:.5f}')
    if best_epoch is not None and best_epoch <= len(history['K_pred']):
        K_best = history['K_pred'][best_epoch - 1]
        ax.plot(best_epoch, K_best, 'g*', markersize=12,
                label=f'Best: {K_best:.5f}')
        ax.axvline(best_epoch, color='g', linestyle=':', alpha=0.5)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('K')
    K_final = history['K_pred'][best_epoch - 1] if best_epoch else history['K_pred'][-1]
    rel_K = relative_error(K_final, K_true)
    ax.set_title(f'K  (best: {K_final:.5f}, rel: {rel_K:.2%})')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fname = os.path.join(save_dir, f'training_{tag}.png')
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"  Plot training salvato: {fname}")


def _plot_fields(model, solution, device, save_dir, tag):
    """Plotta i campi u, v: dati vs predetti dalla PINN (stazionario)."""
    model.eval()
    u_data = solution['u'].numpy()
    v_data = solution['v'].numpy()
    x = solution['x']
    y = solution['y']
    N = len(x)
    L = solution['L']

    xx, yy = torch.meshgrid(x, y, indexing='ij')
    xy_grid = torch.stack([xx.flatten(), yy.flatten()], dim=-1).to(device)

    with torch.no_grad():
        uv_pred = model(xy_grid).cpu().numpy()
    u_pred = uv_pred[:, 0].reshape(N, N)
    v_pred = uv_pred[:, 1].reshape(N, N)

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    extent = [0, L, 0, L]

    im0 = axes[0, 0].imshow(u_data.T, origin='lower', extent=extent, cmap='viridis')
    axes[0, 0].set_title('u (dati)')
    plt.colorbar(im0, ax=axes[0, 0], fraction=0.046)

    im1 = axes[0, 1].imshow(u_pred.T, origin='lower', extent=extent, cmap='viridis')
    axes[0, 1].set_title('u (PINN)')
    plt.colorbar(im1, ax=axes[0, 1], fraction=0.046)

    im2 = axes[0, 2].imshow(np.abs(u_data - u_pred).T, origin='lower', extent=extent, cmap='hot')
    axes[0, 2].set_title('|u_data - u_pred|')
    plt.colorbar(im2, ax=axes[0, 2], fraction=0.046)

    im3 = axes[1, 0].imshow(v_data.T, origin='lower', extent=extent, cmap='viridis')
    axes[1, 0].set_title('v (dati)')
    plt.colorbar(im3, ax=axes[1, 0], fraction=0.046)

    im4 = axes[1, 1].imshow(v_pred.T, origin='lower', extent=extent, cmap='viridis')
    axes[1, 1].set_title('v (PINN)')
    plt.colorbar(im4, ax=axes[1, 1], fraction=0.046)

    im5 = axes[1, 2].imshow(np.abs(v_data - v_pred).T, origin='lower', extent=extent, cmap='hot')
    axes[1, 2].set_title('|v_data - v_pred|')
    plt.colorbar(im5, ax=axes[1, 2], fraction=0.046)

    F_true = solution['F']
    K_true = solution['K']
    F_pred = model.F_param.item()
    K_pred = model.K_param.item()
    rel_F = relative_error(F_pred, F_true)
    rel_K = relative_error(K_pred, K_true)
    fig.suptitle(
        f'Gray-Scott Inverse: F_true={F_true:.5f}, K_true={K_true:.5f} | '
        f'F_pred={F_pred:.5f} (rel:{rel_F:.2%}), K_pred={K_pred:.5f} (rel:{rel_K:.2%})',
        fontsize=12,
    )
    plt.tight_layout()
    fname = os.path.join(save_dir, f'fields_{tag}.png')
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"  Plot campi salvato: {fname}")


def _plot_fields_timedep(model, solution, device, save_dir, tag):
    """
    Plotta i campi u, v a diversi timestep: dati vs predetti dalla PINN
    (versione time-dependent).
    Mostra 3 timestep: inizio, meta', fine.
    """
    model.eval()
    u_snaps = solution['u_snapshots']  # (T, N, N)
    v_snaps = solution['v_snapshots']
    t_snaps = solution['t_snapshots']
    x = solution['x']
    y = solution['y']
    N = len(x)
    L = solution['L']
    T = len(t_snaps)

    # Seleziona 3 timestep
    snap_indices = [0, T // 2, T - 1]
    n_snaps = len(snap_indices)

    xx, yy = torch.meshgrid(x, y, indexing='ij')
    xx_flat = xx.flatten()
    yy_flat = yy.flatten()

    fig, axes = plt.subplots(2, n_snaps * 2, figsize=(6 * n_snaps, 10))

    for col, si in enumerate(snap_indices):
        t_val = t_snaps[si].item()
        u_true = u_snaps[si].numpy()
        v_true = v_snaps[si].numpy()

        # Predizione PINN
        t_col = torch.full((N * N,), t_val)
        xyt = torch.stack([xx_flat, yy_flat, t_col], dim=-1).to(device)
        with torch.no_grad():
            uv_pred = model(xyt).cpu().numpy()
        u_pred = uv_pred[:, 0].reshape(N, N)
        v_pred = uv_pred[:, 1].reshape(N, N)

        extent = [0, L, 0, L]
        c_data = col * 2
        c_pred = col * 2 + 1

        # u row
        im0 = axes[0, c_data].imshow(u_true.T, origin='lower', extent=extent,
                                       cmap='viridis', vmin=0, vmax=1)
        axes[0, c_data].set_title(f'u data\nt={t_val:.0f}', fontsize=9)
        plt.colorbar(im0, ax=axes[0, c_data], fraction=0.046)

        im1 = axes[0, c_pred].imshow(u_pred.T, origin='lower', extent=extent,
                                       cmap='viridis', vmin=0, vmax=1)
        axes[0, c_pred].set_title(f'u PINN\nt={t_val:.0f}', fontsize=9)
        plt.colorbar(im1, ax=axes[0, c_pred], fraction=0.046)

        # v row
        im2 = axes[1, c_data].imshow(v_true.T, origin='lower', extent=extent,
                                       cmap='viridis', vmin=0, vmax=0.5)
        axes[1, c_data].set_title(f'v data\nt={t_val:.0f}', fontsize=9)
        plt.colorbar(im2, ax=axes[1, c_data], fraction=0.046)

        im3 = axes[1, c_pred].imshow(v_pred.T, origin='lower', extent=extent,
                                       cmap='viridis', vmin=0, vmax=0.5)
        axes[1, c_pred].set_title(f'v PINN\nt={t_val:.0f}', fontsize=9)
        plt.colorbar(im3, ax=axes[1, c_pred], fraction=0.046)

    F_true = solution['F']
    K_true = solution['K']
    F_pred = model.F_param.item()
    K_pred = model.K_param.item()
    rel_F = relative_error(F_pred, F_true)
    rel_K = relative_error(K_pred, K_true)
    fig.suptitle(
        f'Gray-Scott Time-Dep: F_true={F_true:.5f}, K_true={K_true:.5f} | '
        f'F_pred={F_pred:.5f} (rel:{rel_F:.2%}), K_pred={K_pred:.5f} (rel:{rel_K:.2%})',
        fontsize=11,
    )
    plt.tight_layout()
    fname = os.path.join(save_dir, f'fields_timedep_{tag}.png')
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"  Plot campi time-dep salvato: {fname}")
