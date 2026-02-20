# -*- coding: utf-8 -*-

"""
 Title: TEST 2.
 Description: TEST MODEL (test part).

Modified 19/02/2026. Original created on 25/11/2025
@author: jdviqueira

Copyright 2026 José Daniel Viqueira
"""

import sys
sys.path.append('..')
import argparse

from qurecnets.networks import EMCNet, emcParameters
from qurecnets.unilayers import encodeP2, CZladder2p1
from qurecnets.lossfs import mse, rmse, capacity, PearsonsCorrelation
from qurecnets.outlayers import expectZ
from qurecnets.modelling import Model, recover

import jax.numpy as jnp

import time


origID = sys.argv[1]
model = recover(origID=origID, origpath='outputs/', newID=None, newpath='outputs/')

print('model ID ', model.modelID)
print('orig ID ', model.origID)

t0 = time.time()
predictions = model.predict(origID=None, path='outputs/', shots=None, select_param='best')

t1 = time.time()
print('predictions')
print(predictions[4].shape)
print(t1-t0)

scores = model.evaluate(origID=None, path='outputs/', costfs=None, shots=None, select_param='best')
print('scores')
print(scores)