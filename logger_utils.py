"""
Utilita' per logging e metriche di errore.

TeeLogger: duplica stdout su file e terminale.
Funzioni per errori relativi usate da tutti gli script.
"""

import sys
import os


class TeeLogger:
    """
    Duplica l'output su terminale e su file log.txt.

    Uso:
        logger = TeeLogger('results/log.txt')
        sys.stdout = logger
        print("Questo va sia su terminale che su file")
        sys.stdout = logger.terminal
        logger.close()
    """
    def __init__(self, log_path):
        self.terminal = sys.stdout
        os.makedirs(os.path.dirname(log_path) or '.', exist_ok=True)
        self.log = open(log_path, 'w', encoding='utf-8')

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def close(self):
        self.log.close()


def relative_error(pred, true):
    """Errore relativo: |pred - true| / |true|. Ritorna float."""
    return abs(pred - true) / (abs(true) + 1e-30)


def format_error_line(name, pred, true):
    """
    Formatta una riga di errore con errore assoluto E relativo.

    Esempio output:
        F_pred = 0.042100  (true: 0.042000, err_abs: 1.00e-04, err_rel: 0.24%)
    """
    err_abs = abs(pred - true)
    err_rel = relative_error(pred, true)
    return (f"    {name}_pred = {pred:.6f}  "
            f"(true: {true:.6f}, err_abs: {err_abs:.2e}, "
            f"err_rel: {err_rel:.2%})")


def print_error_table_header():
    """Stampa header per tabella errori con colonna relativa."""
    print(f"  {'#':<4} {'F_true':>8} {'F_pred':>8} {'err_F':>10} {'rel_F':>8} "
          f"{'K_true':>8} {'K_pred':>8} {'err_K':>10} {'rel_K':>8}")
    print("  " + "-" * 80)


def print_error_table_row(idx, F_true, F_pred, K_true, K_pred):
    """Stampa una riga della tabella errori con errori relativi."""
    err_F = abs(F_pred - F_true)
    err_K = abs(K_pred - K_true)
    rel_F = relative_error(F_pred, F_true)
    rel_K = relative_error(K_pred, K_true)
    print(f"  {idx:<4} {F_true:>8.5f} {F_pred:>8.5f} {err_F:>10.2e} {rel_F:>7.2%} "
          f"{K_true:>8.5f} {K_pred:>8.5f} {err_K:>10.2e} {rel_K:>7.2%}")
