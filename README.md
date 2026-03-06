# PINN Inverse per Gray-Scott

Progetto di inferenza inversa dei parametri `F` e `K` del sistema Gray-Scott usando Physics-Informed Neural Networks (PINN), con confronto contro modelli data-driven (CNN/LSTM) e variante parametrica.

## File principali

- `generate_dataset.py`: genera/salva dataset Gray-Scott (`.pt`)
- `main.py`: training PINN inverse per campione
- `parametric_pinn.py`: modello parametrico su spazio `(F, K)`
- `compare_models.py`: confronto PINN vs CNN vs LSTM
- `run_all.py`: orchestrazione completa pipeline

## Setup

```bash
pip install -r requirements.txt
```

## Dataset

Path atteso di default:

- `data/gray_scott_dataset.pt`

Se non esiste, i moduli possono generarlo automaticamente.

## Comandi utili

```bash
python generate_dataset.py
python main.py --quick
python parametric_pinn.py --quick
python compare_models.py --quick
python run_all.py --quick
```

## Output

Ogni modulo salva risultati in una cartella di output (default `results/` o cartelle specifiche modulo), con:

- curve di training
- confronto campi/predizioni
- metriche finali
- `log.txt`

## Nota portfolio

I dataset `.pt` non sono inclusi nel repository: vengono rigenerati localmente.
## Research Profile

- Research keywords: inverse problems, reaction-diffusion PDEs, PINNs, parameter identification, scientific machine learning.
- Positioning: computational research project on physics-informed inference.
- Open-source status: this repository is open source and intended for reproducible research and education.

