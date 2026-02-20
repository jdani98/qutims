# -*- coding: utf-8 -*-

"""
 Title: TOOLS FOR COST CURVES.
 Description: .

Modified 19/02/2026. Original created on 28/11/2025
@author: jdviqueira

Copyright 2026 José Daniel Viqueira
This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or any later version.
"""

import h5py
import numpy as np
import plotly.graph_objects as go


def get_cost_arrays(fname, cost_group_name='run/_vars_/costs'):
    """ Open h5 file with name 'fname' and parse costs group to a numpy array.
    
    Args:
        fname (str): Name of h5 file (including extension).
        cost_group_name (str): String used for the name of the group in the h5 file.
    
    Return:
        np.ndarray: Array of costs for both training and validation sets. shape (epochs,2)
    """
    cost_array = []
    with h5py.File(fname, 'r') as f:
        costs_group = f[cost_group_name]
        for key in sorted(list(map(int, costs_group.keys()))):
            cost_array += [[key]+list(costs_group[str(key)])]

    return np.array(cost_array)


def get_costf_name(fname):
    """ Get cost function name from h5 file to use as ylabel in plots.
    
    Args:
        fname (str): Name of h5 file (including extension).
    
    Return:
        str: Name of cost function. e.g.: rmse.
    """
    try:
        with h5py.File(fname, 'r') as f:
            costf = f['_args_/costf/_class_'][()].decode('utf-8')
        return costf
    except Exception as e:
        print(e)
        return '?'



def plot_costs(fig, fname, cost_group_name='run/_vars_/costs'):
    """ Generate cost curves by reading h5 file with the training information.
    
    Args:
        fig (plotly.graph_objs._figure.Figure): plotly figure object to modify.
        fname (str): Name of h5 file (including extension).
        cost_group_name (str): String used for the name of the group in the h5 file.
    
    Return:
        plotly.graph_objs._figure.Figure: modified plotly figure object.
    """
    data_array = get_cost_arrays(fname, cost_group_name)
    costf_name = get_costf_name(fname)

    X = data_array[:, 0]
    Y1 = data_array[:, 1]
    Y2 = data_array[:, 2]

    min_y1_index = np.argmin(Y1)
    min_y1_x = X[min_y1_index]
    min_y1_y1 = Y1[min_y1_index]
    min_y1_y2 = Y2[min_y1_index]

    min_y2_index = np.argmin(Y2)
    min_y2_x = X[min_y2_index]
    min_y2_y1 = Y1[min_y2_index]
    min_y2_y2 = Y2[min_y2_index]

    # --- TRACE 2: VALIDATION LINE (Y2 vs X) ---
    fig.add_trace(go.Scatter(
        x=X, 
        y=Y2,
        mode='lines',
        name='Valid.',
        line=dict(color='blue')
    ))

    # --- TRACE 1: TRAINING LINE (Y1 vs X) ---
    fig.add_trace(go.Scatter(
        x=X, 
        y=Y1,
        mode='lines',
        name='Train.',
        line=dict(color='red')
    ))

    # --- MARKER 2: VALIDATION LINE VALIDATION MINIMUM ---
    fig.add_trace(go.Scatter(
        x=[min_y2_x],
        y=[min_y2_y2],
        mode='markers',
        name=f'Valid. min.: ({min_y2_x:.2f}, {min_y2_y2:.2f})',
        marker=dict(size=12, color='blue', symbol='star',line=dict(width=1,color='white')),
        #hoverinfo='text',
        #text=[f'Validation minimum: ({min_y2_x:.2f}, {min_y2_y2:.2f})']
    ))


    # --- MARKER 2.2: VALIDATION LINE TRAINING MINIMUM ---
    fig.add_trace(go.Scatter(
        x=[min_y2_x],
        y=[min_y2_y1],
        mode='lines+markers',
        name=f'Valid. min.: ({min_y2_x:.2f}, {min_y2_y1:.2f})',
        marker=dict(size=10, color='red', symbol='cross', line=dict(width=1,color='white')),
        #hoverinfo='text',
        #text=[f'Validation minimum: ({min_y2_x:.2f}, {min_y2_y2:.2f})']
    ))

    # --- MARKER 1.2: TRAINING LINE VALIDATION MINIMUM ---
    fig.add_trace(go.Scatter(
        x=[min_y1_x],
        y=[min_y1_y2],
        mode='markers',
        name=f'Train. min.: ({min_y1_x:.2f}, {min_y1_y2:.2f})',
        marker=dict(size=10, color='blue', symbol='cross', line=dict(width=1,color='white')),
        #hoverinfo='text',
        #text=[f'Training minimum: ({min_y1_x:.2f}, {min_y1_y1:.2f})']
    ))


    # --- MARKER 1: TRAINING LINE TRAINING MINIMUM ---
    fig.add_trace(go.Scatter(
        x=[min_y1_x],
        y=[min_y1_y1],
        mode='markers',
        name=f'Train. min.: ({min_y1_x:.2f}, {min_y1_y1:.2f})',
        marker=dict(size=12, color='red', symbol='star', line=dict(width=1,color='white')),
        #hoverinfo='text',
        #text=[f'Training minimum: ({min_y1_x:.2f}, {min_y1_y1:.2f})']
    ))

    fig.update_layout(
        title='Cost Curves',
        xaxis_title='epoch',
        yaxis_title='cost (%s)' %costf_name,
        yaxis_type='log',
        hovermode="x unified"
    )

    return fig



def main():
    import sys
    import argparse
    import plotly.graph_objects as go
    import plotly.io as pio

    parser = argparse.ArgumentParser(description="Cost function curves viewer. Run in login session.")
    parser.add_argument("filename", help="The HDF5 file (and path) to open.")
    args = parser.parse_args()

    fig = go.Figure()
    fig = plot_costs(fig, args.filename)

    fig.show()