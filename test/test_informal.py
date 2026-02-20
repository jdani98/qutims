# -*- coding: utf-8 -*-

"""
 Title: TEST 5.
 Description: Test training class in modelling.

Created 12/02/2026
@author: jdviqueira

Copyright 2026 José Daniel Viqueira
"""

import sys
sys.path.append('..')
import argparse

from qurecnets.networks import EMCNet, emcParameters
from qurecnets.unilayers import encodeP2, CZladder2p1
from qurecnets.lossfs import mse, rmse
from qurecnets.outlayers import expectZ
from qurecnets.modelling import Trainer, Model, recover#

import jax
import jax.numpy as jnp
import optax

import time
import pandas as pd


#jax.distributed.initialize()

# # 1. Create the parser
# parser = argparse.ArgumentParser(description="Launch experiment with parsed arguments")
    
# # 2. Define the flags (expected arguments)
# parser.add_argument('-id', '--jobid', type=str, required=True, help='SLURM job ID.')
# parser.add_argument('-nt', type=int, required=True, help='Number of timesteps.')
# parser.add_argument('-ne', type=int, required=True, help='Number of reg. E qubits.')
# parser.add_argument('-nm', type=int, required=True, help='Number of reg. M qubits.')
# parser.add_argument('-nl', type=int, required=True, help='Number of layers in evolution.')
# parser.add_argument('-nx', type=int, required=True, help='Data re-uploading order')
# parser.add_argument('-nw', '--Nwout', type=int, required=True, help='Number of points (outputs) to predict.')
# parser.add_argument('-nf', '--norm_factor', type=float, required=False, help='Normalization factor divided by pi for inputs. Default is 1.', default=1)
# parser.add_argument('-sf', '--shuffle', type=int, required=False, help='Activate/deactivate (1/0) shuffle when running samples. Default is 1.', default=1)
# parser.add_argument('-st', '--step_size', type=float, required=False, help='Stepsize in Adam optimizer. Defaults to 0.001.', default=0.001)
# parser.add_argument('-od', '--stm_order', type=int, required=True, help='Short-Term Memory order. The script reads a different data file depending on it.')


nT=10; nE=1; nM=2; nL=3; nx=3
stm_order=1
job_id=sys.argv[1]
norm_factor=1
step_size=0.1
Nwout = 5
print(type(Nwout))

job_id_seed = sum([int(a) for a in job_id.split('-')])

# main
encoder = encodeP2(nE, nx)
evolver = CZladder2p1(nE, nM, nL)
outlayer = expectZ(nE)

qrnn = EMCNet(nT=nT, nE=nE, nM=nM, encoder=encoder, evolver=evolver, outlayer=outlayer, par_rng=job_id_seed)


lossf = mse()
costf = rmse()

opt = optax.adam(learning_rate=step_size, b1=0.9, b2=0.999, eps=1.e-8, mu_dtype=jnp.float32)
dfname = 'random_uniform_251125s_3000p_1o.npy'

ddist_seed = 40

rng = jax.random.PRNGKey(ddist_seed)
param_init = jax.random.uniform(rng, qrnn.encoder.Nparams+qrnn.evolver.Nparams+qrnn.outlayer.Nparams)

print('main param_init ', param_init, type(param_init))
print(isinstance(param_init,jnp.ndarray))


TRAINING = Model(network=qrnn, lossf=lossf, costf=costf, wout=Nwout, 
                datfile=dfname, partitions=(0.7,0.15,0.15), ddist_seed=ddist_seed, norm_factor=jnp.pi, normalize=False,
                modelID=job_id+'-'+str(stm_order),
                main_seed=int(job_id_seed),
                optimizer_name='adam',
                optimizer_args={'learning_rate':step_size},
                param_init=param_init, epochs=10, grad='autodiff', shuffle=True,
                shuf_seed=int(job_id_seed), batch_size=1, early_stop=jnp.inf, shots=None, eps=1.e-7,
                )
# param_init will raise a warning but the seed is actually specified when we instantiate qrnn_model
print(TRAINING.wout)
print(TRAINING.info)

t0 = time.time()
result = TRAINING.fit(path='outputs/', save_object=True , save_hdf5=True , saveshuffle=False, checkpoint=3, verbose=1, saveparam=1, savegrad=1, savegradN=1, saveloss=False, savecost=True)
t1 = time.time()

#jax.wait_until_finished()

print(result)
print(t1-t0)

print('############')

t0 = time.time()
result = TRAINING.predict(job_id+'-1', path='outputs/')
scores = TRAINING.evaluate(job_id+'-1', path='outputs/', costfs=[mse(),rmse()])
t1 = time.time()
#print(result)
print(scores)
print(t1-t0)

# print('############')

recovering = recover(origpath='outputs/', origID=job_id+'-1')
scorest = recovering.evaluate(job_id+'-1', path='outputs/', costfs=[mse(),rmse()])


# t0 = time.time()
# result = recovering.fit(path='outputs/', save_object=True , save_hdf5=True , saveshuffle=False, checkpoint=1, verbose=1, saveparam=1, savegrad=1, savegradN=1, saveloss=False, savecost=True)
# t1 = time.time()
# print(result)
# print(t1-t0)