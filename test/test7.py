"""
 Title: TEST 7.
 Description: TEST CIRCUIT PLOTTING TOOL.

Created 20/02/2026
@author: jdviqueira

Copyright 2026 José Daniel Viqueira
"""

# NOT TESTED

# import sys
# import argparse

# from qurecnets.networks import EMCNet, emcParameters
# from qurecnets.unilayers import encodeP2, CZladder2p1
# from qurecnets.lossfs import mse, rmse, capacity, PearsonsCorrelation
# from qurecnets.outlayers import expectZ
# from qurecnets.modelling import Model, recover, prepare_data, prepare_testdata

# import jax.numpy as jnp

# from tools.plot_series import plot_series_from_data
# import plotly.graph_objects as go


# modelID = sys.argv[1]
# model = recover(origID=modelID, origpath='outputs/', newID=None, newpath='outputs/')

# network = model.network
# encoder_circ = network.encoder.get_instructions_sequence()
# evolver_circ = network.evolver.get_instructions_sequence()
# outlayer_circ = network.outlayer.get_instructions_sequence()

# fig = go.Figure()
# fig = draw_quantum_circuit(fig, 3, circuit)
# fig.show()