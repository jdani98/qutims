# QUTIMS

`QUTIMS` is a repository with **Qu**antum Machine Learning algorithms for
Multivariate **Tim**e **S**eries prediction. QUTIMS tasks are performed
through Quantum Recurrent Neural Networks (QRNNs), which at the NISQ era of
quantum computing are mainly emulated with a classical computer. The
repository contains **QURECNETS**, a 100 \% python module to train and test
**Qu**antum **Rec**urrent Neural **Net**work**s** and make accurate
multivariate time series predictions. **QURECNETS** relies on a specific
Density Matrix method that emulates QRNNs, written entirely on top of
[JAX](https://github.com/jax-ml/jax), so the same code can run on CPU or GPU
and be differentiated with `jax.grad`.

The distribution is named **`qutims`**; the importable module is
**`qurecnets`**.

> Version 0.4 is an experimental release. The API may change.

## How `qurecnets` works

The model is an **Exchange–Memory Controlled QRNN (EMC-QRNN)** built from two
quantum registers:

- **E (Exchange):** `nE` qubits that receive the input at each time step.
- **M (Memory):** `nM` qubits that carry information through time.

At every time step `t`:

1. **Encoding.** A parameterized encoder unitary `V(x_t)` maps the classical input
   `x_t = (x_1, ..., x_nE)` into a state of register E.
2. **Evolution.** A parameterized ansatz/unitary `U` acts on E + M.
3. **Readout.** An output layer maps the probabilities `p_k` to a scalar per
   time step, for example the Z-expectation value plus an optional bias.
   Simulated shot noise can also be added.


## Repository contents

```text
qurecnets/   core library
tools/       HDF5, plotting and cost-curve command-line utilities
test/        usage and regression examples
setup.py     package metadata and dependencies
```

## Module layout

| Module | Purpose |
| --- | --- |
| `qurecnets.qualgebra` | Basic states, gates (`Rx`, `Ry`, `Rz`, `H`, ...) and helpers. |
| `qurecnets.unilayers` | Encoders (`encodeP2`, `encodeP3`) and evolver ansätze (`CZladder2p1`, `CZme3`, `RealAmplitudes`). |
| `qurecnets.outlayers` | Readout operators such as `expectZ` and `prob00`, including bias and shot noise. |
| `qurecnets.networks` | `EMCNet`, the density-matrix QRNN emulator, and its parameter container `emcParameters`. |
| `qurecnets.lossfs` | Loss and metric functions: MSE, RMSE, Pearson correlation, capacity, binary cross-entropy. |
| `qurecnets.modelling` | Data preparation, `Trainer`/`Model`, `fit`, `predict`, `evaluate` and `recover`. |
| `qurecnets.phys` | Physical quantities for monitoring, such as purity and von Neumann entropy. |
| `qurecnets.utils` | HDF5 helpers and other utilities. |

## Installation

### Requirements

- Python 3 with `pip` (a fresh virtual environment is recommended).
- JAX and JAXLIB, Optax, Orbax Checkpoint, NumPy and h5py. These are declared
  in `setup.py` and installed automatically.
- Optional plotting tools: Plotly, Kaleido and Pandas (`viz` extra).

### From a clone (editable install with viz extra)

```bash
git clone git@github.com:jdani98/qutims_dev.git
cd qutims_v04

python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -e ".[viz]"
```

### Build and install a source distribution

```bash
python setup.py sdist
pip install dist/qutims-0.4.0.tar.gz
```

### GPU support

`pip install` installs the default (CPU) JAX build. To use a GPU, install the
JAX build matching your CUDA version first, following the official JAX
installation instructions, for example:

```bash
pip install --upgrade "jax[cuda12]"
pip install -e ".[viz]"
```

The package then uses the GPU automatically when JAX detects one.

### Command-line tools

The installation also provides:

- `vi5` — browse HDF5 training files.
- `plot-series` — plot time series and predictions.
- `cost-curves` — plot training/validation cost curves.

These tools require the `viz` extra.

## Quick start

```python
import jax
import jax.numpy as jnp

from qurecnets.networks import EMCNet
from qurecnets.unilayers import encodeP2, RealAmplitudes
from qurecnets.outlayers import expectZ

nT, nE, nM, nL, nx = 10, 1, 2, 3, 3

qrnn = EMCNet(
    nT=nT,
    nE=nE,
    nM=nM,
    encoder=encodeP2(nE=nE, nx=nx),
    evolver=RealAmplitudes(nE=nE, nM=nM, nL=nL, entanglement="linear"),
    outlayer=expectZ(nE=nE, bias=True),
    par_seed=0,
    shots=0,          # 0 = exact expectation values, no shot noise
)

x = jax.random.uniform(jax.random.PRNGKey(0), (nT, nE))
params = qrnn.getRndParameters()
y = qrnn(params, x)   # shape: (nT,)
```

## Coding

`Model` (in `qurecnets.modelling`) wraps the network, loss function, data and
optimizer. Data files contain columns `t, x_1, ..., x_nV, y`; the number of
input variables `nV` must be `1` or `nE`. The series is split into windows of
`nT` time steps, and `nwout` selects how many final points of each window are
used as targets.

```python
from qurecnets.lossfs import mse, rmse
from qurecnets.modelling import Model

model = Model(
    network=qrnn,
    lossf=mse(),
    costf=rmse(),
    nwout=5,
    datfile="data.npy",
    partitions=(0.7, 0.15, 0.15),
    norm_factor=jnp.pi,
    normalize=False,
    epochs=30,
    batch_size=1,
)

model.fit(path="outputs/", verbose=1)
scores = model.evaluate(path="outputs/")
```

Training saves an HDF5 summary (`tra<ID>.hdf5`), a log file and an Orbax
checkpoint. Saved models can be reloaded with `recover`, then queried with
`predict` and `evaluate`:

```python
from qurecnets.modelling import recover

model = recover(origID="my-model", origpath="outputs/", newpath="outputs/")
scores = model.evaluate(origID="my-model", path="outputs/")
```

## Reference
The original work about Density Matrix emulation of QRNNs has been published
at [arXiv:2310.20671](https://arxiv.org/abs/2310.20671).

## Contact
The author encourages the user to contact him in case of doubt or need for
further details by emailing ``jdviqueira@cesga.es`` or 
``josedaniel.viqueira@rai.usc.es``.

## Acknowledgments
We thank the [CESGA](https://www.cesga.es/en/home-2/) Quantum Computing Group
members and [G. Ferro](https://github.com/gonfeco) for their feedback and 
the stimulating intellectual environment they provide. This work was
supported by Axencia Galega de Innovación through the Grant Agreement
*"Despregamento dunha infraestructura baseada en tecnoloxías cuánticas da
información que permita impulsar a I+D+I en Galicia"* within the program
FEDER Galicia 2014-2020, by  MICIU/AEI/10.13039/501100011033 and by ERDF/EU
(grant PID2024-159713OB-I00). J. D. Viqueira was supported by *Axencia Galega
de Innovación* (Xunta de Galicia) through the *"Programa de axudas á etapa
predoutoral"* (grant IN606A-2023/011). The simulations reported in this work
were performed using Galicia Supercomputing Center (CESGA) FinisTerrae III
supercomputer with financing from the Programa Operativo Plurirregional de
Espa˜na 2014-2020 of ERDF, ICTS-2019-02-CESGA-3, and the Qmio quantum
infrastructure, with financing from the European Union, through the Programa
Operativo Galicia 2014-2020 of ERDF REACT EU, as part of the European Union’s
response to the COVID-19 pandemic.