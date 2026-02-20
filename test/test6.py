"""
 Title: TEST 6.
 Description: TEST PHYS AND MONITOR.

Created 23/12/2025
@author: jdviqueira

Copyright 2025 José Daniel Viqueira
"""

# NOT TESTED

# import sys
# sys.path.append('..')

# from qurecnets.emc import emulator, emulator_ext, emcParameters
# from qurecnets.unilayers import encodeP2, CZladder2p1, HaarRandom
# from qurecnets.lossfs import mse, rmse
# from qurecnets.outlayers import expectZ
# from qurecnets.modelling import training
# from qurecnets.phys import purity,entropyVN

# import numpy as np


# # model config
# nT=40; nE=2; nM=5; nx=0

# # job identifier and seed for random number generation
# job_id = '789'

# # main
# encoder = encodeP2(nE, nx)
# evolver = HaarRandom(nE, nM)
# outlayer = expectZ(nE,False)

# qrnn_model = emulator_ext(nT=nT, nE=nE, nM=nM, encoder=encoder, evolver=evolver, outlayer=outlayer, par_rng=int(job_id))

# rng = np.random.default_rng(int(job_id))
# param_init = qrnn_model.getRndParameters()
# print('param_init', param_init)
# print('evolver parameter ', param_init.evolve.bit_generator.state)
# param_init = qrnn_model.getRndParameters()
# print('param_init', param_init)
# print('evolver parameter ', param_init.evolve.bit_generator.state)

# x = rng.random((nT,nE))


# purity = purity()
# entropy = entropyVN()
# result = qrnn_model.monitor(param_init,x,global_mag=[purity],sysE_mag=[purity],sysM_mag=[purity])
# print(result)
# print(purity.minimal(nE+nM))
# print(purity.minimal(nE))
# print(purity.minimal(nM))

# print()
# result = qrnn_model.monitor(param_init,x,global_mag=[purity],sysE_mag=[purity],sysM_mag=[purity])
# print(result)
# print(purity.minimal(nE+nM))
# print(purity.minimal(nE))
# print(purity.minimal(nM))