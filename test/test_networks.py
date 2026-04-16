# -*- coding: utf-8 -*-

"""
 Title: TEST NETWORKS.
 Description: TEST EMCNet en networks.

Modified 19/02/2026. Original reated 25/11/2025
@author: jdviqueira

Copyright 2026 José Daniel Viqueira
"""

import os
os.environ["JAX_TRACEBACK_FILTERING"] = "off"

import sys
#sys.path.append('..')
import argparse

from qurecnets.networks import EMCNet, emcParameters
from qurecnets.unilayers import encodeP2, CZladder2p1, RealAmplitudes
from qurecnets.lossfs import mse, rmse
from qurecnets.outlayers import expectZ
from qurecnets.modelling import Model

import jax
import jax.numpy as jnp
import optax

import time


#jax.distributed.initialize() # !!! activate only if using sbatch

nT=10; nE=1; nM=2; nL=3; nx=3

# main
encoder = encodeP2(nE=nE, nx=nx)
evolver = RealAmplitudes(nE=nE, nM=nM, nL=nL, entanglement='linear')
outlayer = expectZ(nE=nE, bias=True)

qrnn = EMCNet(nT=nT, nE=nE, nM=nM, encoder=encoder, evolver=evolver, outlayer=outlayer, par_seed=0, shots=100, shot_seed=1)


gen_data_key = jax.random.PRNGKey(456)
xin = jax.random.uniform(gen_data_key, (nT,nE))
print('xin')
print(xin)

param = qrnn.getRndParameters()
print('param')
print(param)

result = qrnn(theta=param, x=xin, shots=None, shot_seed=2)
print('result')
print(result)