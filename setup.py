from setuptools import setup, find_packages

setup(
    name="qutims",
    version="0.4.0",
    description="QUTIMS is a repository with Quantum Machine Learning algorithms for Multivariate Time Series prediction." \
    "QUTIMS tasks are performed through Quantum Recurrent Neural Networks (QRNNs), which at the NISQ era of quantum" \
    "computing are mainly emulated through classical computers. The repository contains QURECNETS, a 100 % python module to" \
    "train and test Quantum Recurrent Neural Networks and make accurate multivariate time series predictions. QURECNETS relies" \
    "on a specific Density Matrix method that emulates QRNNs. JAX enables accelerated routines to be run on CPU and GPU.  " \
    "Version 0.4 is unstable and this is a second release, enhanced with JAX, for running advanced experiments.",
    author="J.D. Viqueira",
    author_email="jdviqueira@cesga.es",
    license="GNU General Public License version 3",
    packages=find_packages(),
    install_requires=["jax>=0.6.2", "jaxlib>=0.6.2", "optax>=0.2.6", "orbax-checkpoint>=0.11.32", "h5py>=3.15.1", "numpy>=1.26.4"],
    extras_require={"viz": ["plotly", "kaleido", "pandas"],},
    entry_points={'console_scripts': ['vi5 = tools.vihdf5:main', 'plot-series = tools.plot_series:main', 'cost-curves = tools.cost_curves:main']} #TODO: add draw_circ
)

# > python setup.py sdist
# > mamba env create -f pennydask.yaml -n qutims-v0.4.0 # pennydask contains "clean" environment with only pennylane and dask
# > pip install dist/qutims-0.4.0.tar.gz #((!) use which pip)
# > conda install plotly h5py
# > pip install --upgrade kaleido #((!) use which pip)
# > plotly_get_chrome
# > conda env export > qutims-v0.4.0.yml
# > mamba env create -f qutims-v0.4.0 -n qutims-v0.4.0 # for direct environment creation with all the packages

# 20/02:
# conda create -n qutims-v0.4.0
# which pip
# path/pip install -e ".[viz]"