"""
Solver numerico per il sistema Gray-Scott tramite differenze finite su GPU (PyTorch).

    du/dt = Du * laplacian(u) - u*v^2 + F*(1-u)
    dv/dt = Dv * laplacian(v) + u*v^2 - (F+K)*v

Condizioni al contorno periodiche, schema esplicito Eulero.
Il Laplaciano viene calcolato tramite conv2d per sfruttare la GPU.

Supporta diversi tipi di condizione iniziale per favorire pattern
diversi (strisce, macchie, labirinti, ecc.).
"""

import torch
import torch.nn.functional as F_torch


def build_laplacian_kernel(dx: float, device: torch.device) -> torch.Tensor:
    """Kernel 3x3 per il Laplaciano 2D (5-point stencil) / dx^2."""
    kernel = torch.tensor(
        [[0.0, 1.0, 0.0],
         [1.0, -4.0, 1.0],
         [0.0, 1.0, 0.0]],
        device=device
    ) / (dx ** 2)
    # Shape: (1, 1, 3, 3) per conv2d
    return kernel.unsqueeze(0).unsqueeze(0)


def laplacian_periodic(field: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    """
    Calcola il Laplaciano con condizioni periodiche.
    field: (1, 1, N, N)
    """
    # Padding circolare di 1 pixel su ogni lato
    padded = F_torch.pad(field, (1, 1, 1, 1), mode='circular')
    return F_torch.conv2d(padded, kernel)


def _init_center_square(u, v, N, rng_torch):
    """Perturbazione centrale: quadrato di ~20 pixel al centro."""
    r = N // 10
    cx, cy = N // 2, N // 2
    u[:, :, cx - r:cx + r, cy - r:cy + r] = 0.50
    v[:, :, cx - r:cx + r, cy - r:cy + r] = 0.25
    u += 0.01 * torch.randn_like(u)
    v += 0.01 * torch.randn_like(v)
    return u, v


def _init_random_seeds(u, v, N, rng_torch, n_seeds=25):
    """Semi casuali distribuiti: favorisce pattern a macchie distribuite."""
    for _ in range(n_seeds):
        cx = torch.randint(5, N - 5, (1,)).item()
        cy = torch.randint(5, N - 5, (1,)).item()
        r = max(2, N // 40)
        x0, x1 = max(cx - r, 0), min(cx + r, N)
        y0, y1 = max(cy - r, 0), min(cy + r, N)
        u[:, :, x0:x1, y0:y1] = 0.50
        v[:, :, x0:x1, y0:y1] = 0.25
    u += 0.01 * torch.randn_like(u)
    v += 0.01 * torch.randn_like(v)
    return u, v


def _init_stripes_h(u, v, N, rng_torch, n_stripes=6):
    """Strisce orizzontali: favorisce pattern a strisce."""
    stripe_width = max(2, N // (n_stripes * 3))
    for i in range(n_stripes):
        cy = int((i + 0.5) * N / n_stripes)
        y0 = max(cy - stripe_width, 0)
        y1 = min(cy + stripe_width, N)
        u[:, :, :, y0:y1] = 0.50
        v[:, :, :, y0:y1] = 0.25
    u += 0.02 * torch.randn_like(u)
    v += 0.02 * torch.randn_like(v)
    return u, v


def _init_stripes_v(u, v, N, rng_torch, n_stripes=6):
    """Strisce verticali: favorisce pattern a strisce."""
    stripe_width = max(2, N // (n_stripes * 3))
    for i in range(n_stripes):
        cx = int((i + 0.5) * N / n_stripes)
        x0 = max(cx - stripe_width, 0)
        x1 = min(cx + stripe_width, N)
        u[:, :, x0:x1, :] = 0.50
        v[:, :, x0:x1, :] = 0.25
    u += 0.02 * torch.randn_like(u)
    v += 0.02 * torch.randn_like(v)
    return u, v


def _init_ring(u, v, N, rng_torch):
    """Anello al centro: favorisce pattern concentrici/macchie."""
    cx, cy = N // 2, N // 2
    r_outer = N // 4
    r_inner = N // 6
    for i in range(N):
        for j in range(N):
            dist = ((i - cx) ** 2 + (j - cy) ** 2) ** 0.5
            if r_inner <= dist <= r_outer:
                u[:, :, i, j] = 0.50
                v[:, :, i, j] = 0.25
    u += 0.01 * torch.randn_like(u)
    v += 0.01 * torch.randn_like(v)
    return u, v


def _init_noise(u, v, N, rng_torch):
    """Rumore uniforme forte: lascia che il sistema scelga il pattern."""
    u = 1.0 - 0.5 * torch.rand_like(u)
    v = 0.25 * torch.rand_like(v)
    return u, v


# Dizionario delle condizioni iniziali disponibili
INIT_MODES = {
    'center_square': _init_center_square,
    'random_seeds': _init_random_seeds,
    'stripes_h': _init_stripes_h,
    'stripes_v': _init_stripes_v,
    'ring': _init_ring,
    'noise': _init_noise,
}


def solve_gray_scott(
    F: float,
    K: float,
    Du: float = 2e-5,
    Dv: float = 1e-5,
    L: float = 2.5,
    N: int = 128,
    dt: float = 1.0,
    n_steps: int = 60000,
    device: torch.device = torch.device('cpu'),
    seed: int = 42,
    init_mode: str = 'center_square',
    save_every: int = 0,
) -> dict:
    """
    Risolve il sistema Gray-Scott.

    Parametri
    ---------
    F : float  - feed rate
    K : float  - kill rate
    Du, Dv : float - coefficienti di diffusione
    L : float  - lato del dominio quadrato [0, L]^2
    N : int    - numero di punti griglia per lato
    dt : float - passo temporale
    n_steps : int - numero di passi temporali
    device : torch.device
    seed : int
    init_mode : str - tipo di condizione iniziale
        Opzioni: 'center_square', 'random_seeds', 'stripes_h',
                 'stripes_v', 'ring', 'noise'
    save_every : int - salva snapshot ogni N step (0 = solo stato finale)

    Ritorna
    -------
    dict con chiavi: 'u', 'v', 'x', 'y', 'F', 'K', 'Du', 'Dv', 'init_mode'
        Se save_every == 0:
            u, v: (N, N) tensori sullo stato finale
        Se save_every > 0:
            u, v: (N, N) stato finale
            u_snapshots, v_snapshots: (T, N, N) snapshot temporali
            t_snapshots: (T,) tempi corrispondenti
    """
    torch.manual_seed(seed)
    dx = L / N

    # Griglia
    x = torch.linspace(0, L - dx, N)
    y = torch.linspace(0, L - dx, N)

    # Condizione iniziale: u=1 ovunque, v=0 ovunque
    u = torch.ones(1, 1, N, N, device=device)
    v = torch.zeros(1, 1, N, N, device=device)

    # Applica la condizione iniziale scelta
    init_fn = INIT_MODES.get(init_mode, _init_center_square)
    u, v = init_fn(u, v, N, None)
    u.clamp_(0, 1)
    v.clamp_(0, 1)

    lap_kernel = build_laplacian_kernel(dx, device)

    # Snapshot temporali
    snapshots_u = []
    snapshots_v = []
    snapshots_t = []

    if save_every > 0:
        # Salva condizione iniziale (t=0)
        snapshots_u.append(u.squeeze().cpu().clone())
        snapshots_v.append(v.squeeze().cpu().clone())
        snapshots_t.append(0.0)

    # Integrazione temporale (Eulero esplicito)
    for step in range(n_steps):
        lap_u = laplacian_periodic(u, lap_kernel)
        lap_v = laplacian_periodic(v, lap_kernel)

        uvv = u * v * v

        du = Du * lap_u - uvv + F * (1.0 - u)
        dv = Dv * lap_v + uvv - (F + K) * v

        u = u + dt * du
        v = v + dt * dv

        # Clamp per stabilita' numerica
        u.clamp_(0, 1)
        v.clamp_(0, 1)

        # Salva snapshot se richiesto
        if save_every > 0 and (step + 1) % save_every == 0:
            snapshots_u.append(u.squeeze().cpu().clone())
            snapshots_v.append(v.squeeze().cpu().clone())
            snapshots_t.append((step + 1) * dt)

    result = {
        'u': u.squeeze().cpu(),       # (N, N) - stato finale
        'v': v.squeeze().cpu(),       # (N, N) - stato finale
        'x': x.cpu(),                 # (N,)
        'y': y.cpu(),                 # (N,)
        'F': F,
        'K': K,
        'Du': Du,
        'Dv': Dv,
        'N': N,
        'L': L,
        'init_mode': init_mode,
    }

    if save_every > 0:
        result['u_snapshots'] = torch.stack(snapshots_u)  # (T, N, N)
        result['v_snapshots'] = torch.stack(snapshots_v)  # (T, N, N)
        result['t_snapshots'] = torch.tensor(snapshots_t)  # (T,)
        result['dt'] = dt

    return result


def generate_dataset(
    param_pairs: list[tuple[float, float]],
    device: torch.device = torch.device('cpu'),
    init_mode: str = 'center_square',
    **solver_kwargs,
) -> list[dict]:
    """
    Genera un dataset di soluzioni stazionarie per diverse coppie (F, K).

    Parametri
    ---------
    param_pairs : lista di tuple (F, K)
    device : torch.device
    init_mode : str - tipo di condizione iniziale
    **solver_kwargs : parametri aggiuntivi per solve_gray_scott

    Ritorna
    -------
    lista di dict (un dict per ogni coppia F, K)
    """
    dataset = []
    for i, (F_val, K_val) in enumerate(param_pairs):
        print(f"  Generazione {i+1}/{len(param_pairs)}: "
              f"F={F_val:.4f}, K={K_val:.4f}, init={init_mode} ...")
        sol = solve_gray_scott(
            F=F_val, K=K_val,
            device=device,
            seed=42 + i,
            init_mode=init_mode,
            **solver_kwargs,
        )
        dataset.append(sol)
    return dataset
