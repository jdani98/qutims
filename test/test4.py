"""
 Title: TEST 4.
 Description: TEST PLOT SERIES TOOL.

Modified 19/02/2026. Original created on 11/12/2025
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

from tools.plot_series import plot_series_from_data
import plotly.graph_objects as go

import time


origID = sys.argv[1]
model = recover(origID=origID, origpath='outputs/', newID=None, newpath='outputs/')

print('model ID ', model.modelID)
print('orig ID ', model.origID)

t0 = time.time()
predictions = model.predict(origID=None, path='outputs/', shots=None, select_param='best')
wout = model.wout
norm_factor = model.norm_factor

fig = go.Figure()

fig = plot_series_from_data(fig=fig,data=predictions,wout=wout,norm_factor=norm_factor)

# --- Configuración del Layout (Título y Ejes) ---
fig.update_layout(
    width=4000,
    height=500,
    title=dict(text='Reference series and predictions', x=0.5),
    xaxis=dict(title="time", range=[0,1000], tickmode='linear', dtick=20),
    yaxis=dict(range=[-1,1]),
    #yaxis_title="value",
    hovermode="x unified" # better user experience with interactivity
)

#fig.write_image('series.png')
fig.show() # Muestra la figura