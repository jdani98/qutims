"""
 Title: TEST 5.
 Description: TEST COST CURVES TOOL.

Modified 20/02/2026. Original created on 11/12/2025
@author: jdviqueira

Copyright 2026 José Daniel Viqueira
"""

import sys
sys.path.append('..')

import plotly.graph_objects as go

import plotly.io as pio

from tools.cost_curves import plot_costs

# Opción A: Preferida para VS Code, usa el renderer 'vscode'
#pio.renderers.default = 'vscode'

fname = sys.argv[1]

fig = go.Figure()

fig = plot_costs(fig, fname)


fig.show()
#fig.write_image('results/costs.png')