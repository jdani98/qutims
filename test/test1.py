# -*- coding: utf-8 -*-

"""
 Title: TEST 1.
 Description: TEST TRAINER.

Modified 19/02/2026. Original reated 25/11/2025
@author: jdviqueira

Copyright 2026 José Daniel Viqueira
"""

import sys
sys.path.append('..')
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
job_id=sys.argv[1]
norm_factor=1
step_size=0.001
Nwout = 5

job_id_seed = sum([int(a) for a in job_id.split('-')])

# main
encoder = encodeP2(nE, nx)
evolver = RealAmplitudes(nE, nM, nL, entanglement='etom')
outlayer = expectZ(nE)

qrnn = EMCNet(nT=nT, nE=nE, nM=nM, encoder=encoder, evolver=evolver, outlayer=outlayer, par_seed=job_id_seed)

lossf = mse()
costf = rmse()

opt = optax.adam(learning_rate=step_size, b1=0.9, b2=0.999, eps=1.e-8, mu_dtype=jnp.float32)
dfname = 'random_uniform_251125s_3000p_1o.npy'

ddist_seed = 40

rng = jax.random.PRNGKey(ddist_seed)
param_init = jax.random.uniform(rng, qrnn.encoder.Nparams+qrnn.evolver.Nparams+qrnn.outlayer.Nparams)

TRAINING = Model(network=qrnn, lossf=lossf, costf=costf, nwout=Nwout, 
                datfile=dfname, partitions=(0.7,0.15,0.15), ddist_seed=ddist_seed, norm_factor=jnp.pi, normalize=False,
                modelID=job_id,
                main_seed=int(job_id_seed),
                optimizer_name='adam',
                optimizer_args={'learning_rate':step_size},
                param_init=param_init, epochs=30, grad='autodiff', shuffle=True,
                shuf_seed=int(job_id_seed), batch_size=1, early_stop=jnp.inf, shots=None, eps=1.e-7,
                )
# param_init will raise a warning but the seed is actually specified when we instantiate qrnn_model
print('wout', TRAINING.wout)

print('TRAINING INFO')
print(TRAINING.info)
print()

t0 = time.time()
result = TRAINING.fit(path='outputs/', save_object=True , save_hdf5=True , saveshuffle=False, checkpoint=jnp.inf, verbose=1, saveparam=1, savegrad=1, savegradN=1, saveloss=False, savecost=True)
t1 = time.time()

#jax.wait_until_finished() # !!! activate only if using sbatch

print('result')
print(result)
print(t1-t0)