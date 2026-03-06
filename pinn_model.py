"""
PINN per problema inverso Gray-Scott (stazionario e time-dependent).

Versione STAZIONARIA:
  Dato il campo (u, v) a stato stazionario, la rete:
    - Mappa (x, y) -> (u_pred, v_pred)  tramite MLP
    - Impone il residuo PDE stazionario:
        0 = Du * lap(u) - u*v^2 + F*(1-u)
        0 = Dv * lap(v) + u*v^2 - (F+K)*v

Versione TIME-DEPENDENT:
  Dati gli snapshot (u, v) a diversi tempi, la rete:
    - Mappa (x, y, t) -> (u_pred, v_pred)  tramite MLP
    - Impone il residuo PDE completo:
        du/dt = Du * lap(u) - u*v^2 + F*(1-u)
        dv/dt = Dv * lap(v) + u*v^2 - (F+K)*v

In entrambi i casi, F e K sono nn.Parameter ottimizzabili (problema inverso).
Usa Fourier features per codificare la periodicita' spaziale del dominio.
"""

import math
import torch
import torch.nn as nn


class FourierFeatures(nn.Module):
    """
    Mappa (x, y) in feature di Fourier per imporre periodicita':
      [sin(2*pi*k*x/L), cos(2*pi*k*x/L), sin(2*pi*k*y/L), cos(2*pi*k*y/L)]
    per k = 1, ..., n_freq.
    """
    def __init__(self, L: float, n_freq: int = 8):
        super().__init__()
        self.L = L
        self.n_freq = n_freq
        # Frequenze: 1, 2, ..., n_freq
        freqs = torch.arange(1, n_freq + 1, dtype=torch.float32)
        self.register_buffer('freqs', freqs)  # (n_freq,)

    @property
    def out_dim(self) -> int:
        return 4 * self.n_freq  # sin/cos per x e y

    def forward(self, xy: torch.Tensor) -> torch.Tensor:
        """
        xy: (B, 2) con colonne [x, y]
        Ritorna: (B, 4*n_freq)
        """
        x = xy[:, 0:1]  # (B, 1)
        y = xy[:, 1:2]  # (B, 1)
        freqs = self.freqs.unsqueeze(0)  # (1, n_freq)
        arg_x = 2.0 * math.pi * freqs * x / self.L  # (B, n_freq)
        arg_y = 2.0 * math.pi * freqs * y / self.L  # (B, n_freq)
        return torch.cat([
            torch.sin(arg_x), torch.cos(arg_x),
            torch.sin(arg_y), torch.cos(arg_y),
        ], dim=-1)  # (B, 4*n_freq)


class PINNInverse(nn.Module):
    """
    PINN per il problema inverso Gray-Scott stazionario.

    Input:  (x, y) coordinate spaziali
    Output: (u, v) campi predetti
    Parametri ottimizzabili: F_param, K_param
    """
    def __init__(
        self,
        L: float = 2.5,
        Du: float = 2e-5,
        Dv: float = 1e-5,
        n_freq: int = 8,
        hidden_dim: int = 128,
        n_hidden: int = 5,
        F_init: float = 0.04,
        K_init: float = 0.06,
    ):
        super().__init__()
        self.Du = Du
        self.Dv = Dv
        self.L = L

        # Fourier features per periodicita'
        self.fourier = FourierFeatures(L, n_freq)

        # Parametri da stimare (problema inverso)
        self.F_param = nn.Parameter(torch.tensor(F_init))
        self.K_param = nn.Parameter(torch.tensor(K_init))

        # MLP: Fourier features -> hidden -> (u, v)
        layers = []
        in_dim = self.fourier.out_dim
        for i in range(n_hidden):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.Tanh())
            in_dim = hidden_dim
        layers.append(nn.Linear(hidden_dim, 2))  # output: (u, v)
        layers.append(nn.Sigmoid())  # u, v in [0, 1]
        self.mlp = nn.Sequential(*layers)

        # Inizializzazione Xavier per pesi
        self._init_weights()

    def _init_weights(self):
        for m in self.mlp:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, xy: torch.Tensor) -> torch.Tensor:
        """
        xy: (B, 2)
        Ritorna: (B, 2) con colonne [u, v]
        """
        feat = self.fourier(xy)
        return self.mlp(feat)

    def compute_pde_residual(self, xy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Calcola il residuo PDE stazionario per un batch di punti.

        Ritorna (res_u, res_v) ciascuno di forma (B,)

        Residuo stazionario:
            res_u = Du*(u_xx + u_yy) - u*v^2 + F*(1-u)
            res_v = Dv*(v_xx + v_yy) + u*v^2 - (F+K)*v
        """
        xy = xy.requires_grad_(True)
        uv = self.forward(xy)  # (B, 2)
        u = uv[:, 0]
        v = uv[:, 1]

        # Prime derivate
        grad_u = torch.autograd.grad(
            u, xy, grad_outputs=torch.ones_like(u),
            create_graph=True, retain_graph=True
        )[0]  # (B, 2)
        grad_v = torch.autograd.grad(
            v, xy, grad_outputs=torch.ones_like(v),
            create_graph=True, retain_graph=True
        )[0]  # (B, 2)

        u_x = grad_u[:, 0]
        u_y = grad_u[:, 1]
        v_x = grad_v[:, 0]
        v_y = grad_v[:, 1]

        # Seconde derivate
        u_xx = torch.autograd.grad(
            u_x, xy, grad_outputs=torch.ones_like(u_x),
            create_graph=True, retain_graph=True
        )[0][:, 0]
        u_yy = torch.autograd.grad(
            u_y, xy, grad_outputs=torch.ones_like(u_y),
            create_graph=True, retain_graph=True
        )[0][:, 1]
        v_xx = torch.autograd.grad(
            v_x, xy, grad_outputs=torch.ones_like(v_x),
            create_graph=True, retain_graph=True
        )[0][:, 0]
        v_yy = torch.autograd.grad(
            v_y, xy, grad_outputs=torch.ones_like(v_y),
            create_graph=True, retain_graph=True
        )[0][:, 1]

        F_val = self.F_param
        K_val = self.K_param

        uvv = u * v * v

        res_u = self.Du * (u_xx + u_yy) - uvv + F_val * (1.0 - u)
        res_v = self.Dv * (v_xx + v_yy) + uvv - (F_val + K_val) * v

        return res_u, res_v


class TemporalEncoding(nn.Module):
    """
    Encoding per la coordinata temporale.
    Usa una combinazione di normalizzazione lineare e encoding sinusoidale
    per rappresentare il tempo in modo ricco.

    Output: [t_norm, sin(w1*t), cos(w1*t), sin(w2*t), cos(w2*t), ...]
    dove t_norm = t / T_max (normalizzato in [0, 1]).
    """
    def __init__(self, T_max: float, n_freq_t: int = 4):
        super().__init__()
        self.T_max = T_max
        self.n_freq_t = n_freq_t
        # Frequenze logaritmiche per catturare scale temporali diverse
        freqs = torch.logspace(0, 2, n_freq_t)  # da 1 a 100
        self.register_buffer('freqs', freqs)

    @property
    def out_dim(self) -> int:
        return 1 + 2 * self.n_freq_t  # t_norm + sin/cos per ogni freq

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        t: (B, 1) tempo assoluto
        Ritorna: (B, out_dim)
        """
        t_norm = t / self.T_max  # (B, 1) normalizzato in ~[0, 1]
        freqs = self.freqs.unsqueeze(0)  # (1, n_freq_t)
        arg = 2.0 * math.pi * freqs * t_norm  # (B, n_freq_t)
        return torch.cat([t_norm, torch.sin(arg), torch.cos(arg)], dim=-1)


class PINNInverseTimeDep(nn.Module):
    """
    PINN per il problema inverso Gray-Scott TIME-DEPENDENT.

    Input:  (x, y, t) coordinate spazio-temporali
    Output: (u, v) campi predetti al tempo t
    Parametri ottimizzabili: F_param, K_param

    PDE:
        du/dt = Du * (u_xx + u_yy) - u*v^2 + F*(1-u)
        dv/dt = Dv * (v_xx + v_yy) + u*v^2 - (F+K)*v

    La rete impone il residuo:
        res_u = du/dt - Du*(u_xx+u_yy) + u*v^2 - F*(1-u) ≈ 0
        res_v = dv/dt - Dv*(v_xx+v_yy) - u*v^2 + (F+K)*v ≈ 0
    """
    def __init__(
        self,
        L: float = 2.5,
        T_max: float = 60000.0,
        Du: float = 2e-5,
        Dv: float = 1e-5,
        n_freq: int = 8,
        n_freq_t: int = 4,
        hidden_dim: int = 128,
        n_hidden: int = 5,
        F_init: float = 0.04,
        K_init: float = 0.06,
    ):
        super().__init__()
        self.Du = Du
        self.Dv = Dv
        self.L = L
        self.T_max = T_max

        # Fourier features spaziali (periodicita')
        self.fourier_xy = FourierFeatures(L, n_freq)
        # Encoding temporale
        self.temporal_enc = TemporalEncoding(T_max, n_freq_t)

        # Parametri da stimare (problema inverso)
        self.F_param = nn.Parameter(torch.tensor(F_init))
        self.K_param = nn.Parameter(torch.tensor(K_init))

        # MLP: [fourier_xy || temporal_enc] -> hidden -> (u, v)
        input_dim = self.fourier_xy.out_dim + self.temporal_enc.out_dim
        layers = []
        in_dim = input_dim
        for i in range(n_hidden):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.Tanh())
            in_dim = hidden_dim
        layers.append(nn.Linear(hidden_dim, 2))  # output: (u, v)
        layers.append(nn.Sigmoid())  # u, v in [0, 1]
        self.mlp = nn.Sequential(*layers)

        self._init_weights()

    def _init_weights(self):
        for m in self.mlp:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, xyt: torch.Tensor) -> torch.Tensor:
        """
        xyt: (B, 3) con colonne [x, y, t]
        Ritorna: (B, 2) con colonne [u, v]
        """
        xy = xyt[:, :2]   # (B, 2)
        t = xyt[:, 2:3]   # (B, 1)
        feat_xy = self.fourier_xy(xy)      # (B, 4*n_freq)
        feat_t = self.temporal_enc(t)      # (B, 1+2*n_freq_t)
        feat = torch.cat([feat_xy, feat_t], dim=-1)  # (B, input_dim)
        return self.mlp(feat)

    def compute_pde_residual(self, xyt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Calcola il residuo PDE time-dependent per un batch di punti (x, y, t).

        Residuo:
            res_u = du/dt - Du*(u_xx + u_yy) + u*v^2 - F*(1-u)
            res_v = dv/dt - Dv*(v_xx + v_yy) - u*v^2 + (F+K)*v

        Se il residuo e' 0, la PDE e' soddisfatta.

        Ritorna (res_u, res_v) ciascuno di forma (B,)
        """
        xyt = xyt.requires_grad_(True)
        uv = self.forward(xyt)  # (B, 2)
        u = uv[:, 0]
        v = uv[:, 1]

        # Derivate spaziali e temporali di u rispetto a (x, y, t)
        grad_u = torch.autograd.grad(
            u, xyt, grad_outputs=torch.ones_like(u),
            create_graph=True, retain_graph=True
        )[0]  # (B, 3)
        grad_v = torch.autograd.grad(
            v, xyt, grad_outputs=torch.ones_like(v),
            create_graph=True, retain_graph=True
        )[0]  # (B, 3)

        u_x = grad_u[:, 0]
        u_y = grad_u[:, 1]
        u_t = grad_u[:, 2]  # du/dt
        v_x = grad_v[:, 0]
        v_y = grad_v[:, 1]
        v_t = grad_v[:, 2]  # dv/dt

        # Seconde derivate spaziali
        u_xx = torch.autograd.grad(
            u_x, xyt, grad_outputs=torch.ones_like(u_x),
            create_graph=True, retain_graph=True
        )[0][:, 0]
        u_yy = torch.autograd.grad(
            u_y, xyt, grad_outputs=torch.ones_like(u_y),
            create_graph=True, retain_graph=True
        )[0][:, 1]
        v_xx = torch.autograd.grad(
            v_x, xyt, grad_outputs=torch.ones_like(v_x),
            create_graph=True, retain_graph=True
        )[0][:, 0]
        v_yy = torch.autograd.grad(
            v_y, xyt, grad_outputs=torch.ones_like(v_y),
            create_graph=True, retain_graph=True
        )[0][:, 1]

        F_val = self.F_param
        K_val = self.K_param

        uvv = u * v * v

        # res = du/dt - RHS  =>  se res ≈ 0, la PDE e' soddisfatta
        res_u = u_t - self.Du * (u_xx + u_yy) + uvv - F_val * (1.0 - u)
        res_v = v_t - self.Dv * (v_xx + v_yy) - uvv + (F_val + K_val) * v

        return res_u, res_v
