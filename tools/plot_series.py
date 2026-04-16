# -*- coding: utf-8 -*-

"""
 Title: TOOLS FOR PLOTTING TIME SERIES.
 Description: .

Modified 20/02/2026. Original created on 04/12/2025
@author: jdviqueira

Copyright 2026 José Daniel Viqueira
This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or any later version.
"""

import h5py
import numpy as np
import plotly.graph_objects as go


_DEFAULT_FORMAT = { 'tr':       {'x':   dict(line=dict(color='orange', dash='dot', width=1), opacity=0.75),
                                 'y':   dict(line=dict(color='orange', dash='solid', width=1.5),opacity=1),
                                 'yb':  dict(marker=dict(color='red', size=4, line=dict(width=0.5,color='white')))
                                 },
                    'val':      {'x':   dict(line=dict(color='dodgerblue', dash='dot', width=1),   opacity=0.75),
                                 'y':   dict(line=dict(color='dodgerblue', dash='solid', width=1.5),  opacity=1),
                                 'yb':  dict(marker=dict(color='blue', size=4, line=dict(width=0.5,color='white')))
                                 },
                    'tst':      {'x':   dict(line=dict(color='mediumseagreen', dash='dot', width=1),  opacity=0.75),
                                 'y':   dict(line=dict(color='mediumseagreen', dash='solid', width=1.5),  opacity=1),
                                 'yb':  dict(marker=dict(color='green', size=4, line=dict(width=0.5,color='white')))
                                 },
                    'slided':   {'y':   dict(line=dict(color='green', dash='solid', width=1.5),  opacity=1),
                                 'yb':  dict(marker=dict(color='goldenrod', size=2.5, line=dict(width=0.5,color='white'))),
                                 },    
                    }


def deep_update(original, update_from):
    """
    Recursively updates a dictionary 'original' with key/value pairs from 'update_from'.
    
    If both dictionaries have a common key whose value is a dictionary, 
    the function calls itself to merge that nested dictionary.
    Otherwise, the value in 'original' is overwritten with the value from 'update_from'.

    Args:
        original (dict): The dictionary that will be modified and hold the result.
        update_from (dict): The dictionary containing the updates.

    Return:
        dict: The modified 'original' dictionary.
    """
    for key, value in update_from.items():
        if key in original and isinstance(original[key], dict) and isinstance(value, dict):
            # Recursive Case: If both values are dictionaries, perform a deep merge.
            deep_update(original[key], value)
        else:
            # Base Case: Overwrite the value in 'original' with the new value.
            # This also handles adding entirely new keys from 'update_from'.
            original[key] = value
    
    return original



def plot_series_from_data(fig, data, wout, norm_factor=np.pi, format={}, row=None, col=None):
    """ Generate input, target and predicted series plots with different colors for training, validation, test and fill test sets.

    Args:
        fig (plotly.graph_objs._figure.Figure): Figure to modify.
        data (tuple): Contains training, validation, test and fill test sets.
                        (times_x_tr, times_y_tr, seqcs_xin_tr, seqcs_y_tr, yb_tr, 
                        times_x_val, times_y_val, seqcs_xin_val, seqcs_y_val, yb_val, 
                        times_x_tst, times_y_tst, seqcs_xin_tst, seqcs_y_tst, yb_tst, 
                        times_x_slided, times_y_slided, seqcs_xin_slided, seqcs_y_slided, yb_slided) = data
        wout (Union[list,np.ndarray,int]): Output points (timesteps) per window. If integer, it takes the last ones.
        train_set (tuple): Training set.
        val_set (tuple): Validation set.
        test_set (tuple): Test set.
        slided_set (tuple): Fill test set.
    
    Return:
        fig: Modified figure.
    """

    (times_x_tr, times_y_tr, seqcs_xin_tr, seqcs_y_tr, yb_tr, 
    times_x_val, times_y_val, seqcs_xin_val, seqcs_y_val, yb_val, 
    times_x_tst, times_y_tst, seqcs_xin_tst, seqcs_y_tst, yb_tst, 
    times_x_slided, times_y_slided, seqcs_xin_slided, seqcs_y_slided, yb_slided) = data

    seqcs_xin_tr = seqcs_xin_tr/norm_factor
    seqcs_xin_val = seqcs_xin_val/norm_factor
    seqcs_xin_tst = seqcs_xin_tst/norm_factor
    seqcs_xin_slided = seqcs_xin_slided/norm_factor

    _FORMAT = deep_update(_DEFAULT_FORMAT, format)

    if isinstance(wout,int):
        wout = list(range(-wout,0))

    
    # train_sequences (naranja, dashed)
    for x, y in zip(times_x_tr,  seqcs_xin_tr):
        for yi in y.T:
            fig.add_trace(go.Scatter(x=x, y=yi, mode='lines',  showlegend=False, **_FORMAT['tr']['x']), row=row, col=col)
        #fig.add_trace(go.Scatter(x=x, y=y, mode='lines', name=r'$x_{(t)}$ (tra)', showlegend=False, **_FORMAT['tr']['x']), row=row, col=col)
    fig.add_trace(go.Scatter(x=[None], y=[None], mode='lines', name=r'$x_{(t)}$ (tra)', visible=False, **_FORMAT['tr']['x']), row=row, col=col)
        
    # val_sequences (azul, dashed)
    for x, y in zip(times_x_val, seqcs_xin_val):
        for yi in y.T:
            fig.add_trace(go.Scatter(x=x, y=yi, mode='lines',  showlegend=False, **_FORMAT['val']['x']), row=row, col=col)
    fig.add_trace(go.Scatter(x=[None], y=[None], mode='lines', name=r'$x_{(t)}$ (val)', visible=False, **_FORMAT['val']['x']), row=row, col=col)
        
    # test_sequences (verde, dashed)
    for x, y in zip(times_x_tst, seqcs_xin_tst):
        for yi in y.T:
            fig.add_trace(go.Scatter(x=x, y=yi, mode='lines',  showlegend=False, **_FORMAT['tst']['x']), row=row, col=col)
    fig.add_trace(go.Scatter(x=[None], y=[None], mode='lines', name=r'$x_{(t)}$ (tst)', visible=False, **_FORMAT['tst']['x']), row=row, col=col)
        
    # # Agrega una traza invisible para la leyenda de x(t) (dashed)
    # fig.add_trace(go.Scatter(
    #     x=[None], y=[None],
    #     mode='lines',
    #     line=dict(color='gray', dash='dash', width=1),
    #     name=r'$x_{(t)}$'
    # ))

    # --- Trazas de Secuencias Objetivo (Solid Line) ---

    # train_tarseq (naranja, solid)
    for x, y in zip(times_y_tr, seqcs_y_tr):
        fig.add_trace(go.Scatter(x=x, y=y, mode='lines',  showlegend=False, **_FORMAT['tr']['y']), row=row, col=col)
    fig.add_trace(go.Scatter(x=[None], y=[None], mode='lines', name=r'$y_{(t)}$ (tra)', visible=False, **_FORMAT['tr']['y']), row=row, col=col)
        
    # val_tarseq (azul, solid)
    for x, y in zip(times_y_val, seqcs_y_val):
        fig.add_trace(go.Scatter(x=x, y=y, mode='lines',  showlegend=False, **_FORMAT['val']['y']), row=row, col=col)
    fig.add_trace(go.Scatter(x=[None], y=[None], mode='lines', name=r'$y_{(t)}$ (val)', visible=False, **_FORMAT['val']['y']), row=row, col=col)
    
    # filltest_tarseq (verde, solid)
    for x, y in zip(times_y_slided, seqcs_y_slided):
        fig.add_trace(go.Scatter(x=x, y=y, mode='lines',  showlegend=False, **_FORMAT['slided']['y']), row=row, col=col)
    fig.add_trace(go.Scatter(x=[None], y=[None], mode='lines', name=r'$y_{(t)}$ (sld)', visible=False, **_FORMAT['slided']['y']), row=row, col=col)

    # test_tarseq (verde, solid)
    for x, y in zip(times_y_tst, seqcs_y_tst):
        fig.add_trace(go.Scatter(x=x, y=y, mode='lines',  showlegend=False, **_FORMAT['tst']['y']), row=row, col=col)
    fig.add_trace(go.Scatter(x=[None], y=[None], mode='lines', name=r'$y_{(t)}$ (tst)', visible=False, **_FORMAT['tst']['y']), row=row, col=col)
        


    # train_outputs (red, dots)
    # for x, y in zip(times_y_tr, yb_tr[:,wout]):
    #     fig.add_trace(go.Scatter(x=x, y=y, mode='markers', name=r'$\overline{y}_{(t)}$ (tra)', showlegend=False, **_FORMAT['tr']['yb']), row=row, col=col)
    # fig.add_trace(go.Scatter(x=[None], y=[None], mode='markers', name=r'$\overline{y}_{(t)}$ (tra)', visible=False, **_FORMAT['tr']['yb']), row=row, col=col)
    fig.add_trace(go.Scatter(x=times_y_tr.flatten(), y=yb_tr[:,wout].flatten(), mode='markers', **_FORMAT['tr']['yb']), row=row, col=col)

    # val_outputs (blue, dots)
    # for x, y in zip(times_y_val, yb_val[:,wout]):
    #     fig.add_trace(go.Scatter(x=x, y=y, mode='markers', name=r'$\overline{y}_{(t)}$ (val)', showlegend=False, **_FORMAT['val']['yb']), row=row, col=col)
    # fig.add_trace(go.Scatter(x=[None], y=[None], mode='markers', name=r'$\overline{y}_{(t)}$ (val)', visible=False, **_FORMAT['val']['yb']), row=row, col=col)
    fig.add_trace(go.Scatter(x=times_y_val.flatten(), y=yb_val[:,wout].flatten(), mode='markers', **_FORMAT['val']['yb']), row=row, col=col)

    # filltest_outputs (goldenrod, dots)
    # for x, y in zip(times_y_slided, yb_slided[:,wout]):
    #     fig.add_trace(go.Scatter(x=x, y=y, mode='markers', name=r'$\overline{y}_{(t)}$ (sld)', showlegend=False, **_FORMAT['slided']['yb']), row=row, col=col)
    # fig.add_trace(go.Scatter(x=[None], y=[None], mode='markers', name=r'$\overline{y}_{(t)}$ (sld)', visible=False, **_FORMAT['slided']['yb']), row=row, col=col)
    fig.add_trace(go.Scatter(x=times_y_slided.flatten(), y=yb_slided[:,wout].flatten(), mode='markers', **_FORMAT['slided']['yb']), row=row, col=col)

    # test_outputs (darkgoldenrod, dots)
    # for x, y in zip(times_y_tst, yb_tst[:,wout]):
    #     fig.add_trace(go.Scatter(x=x, y=y, mode='markers', name=r'$\overline{y}_{(t)}$ (tst)', showlegend=False, **_FORMAT['tst']['yb']), row=row, col=col)
    # fig.add_trace(go.Scatter(x=[None], y=[None], mode='markers', name=r'$\overline{y}_{(t)}$ (tst)', visible=False, **_FORMAT['tst']['yb']), row=row, col=col)
    fig.add_trace(go.Scatter(x=times_y_tst.flatten(), y=yb_tst[:,wout].flatten(), mode='markers', **_FORMAT['tst']['yb']), row=row, col=col)

    return fig



def main():
    import sys
    import argparse

    from qurecnets.networks import EMCNet, emcParameters
    from qurecnets.unilayers import encodeP2, CZladder2p1
    from qurecnets.lossfs import mse, rmse, capacity, PearsonsCorrelation
    from qurecnets.outlayers import expectZ
    from qurecnets.modelling import Model, recover, prepare_data, prepare_testdata

    import jax.numpy as jnp

    from tools.plot_series import plot_series_from_data
    import plotly.graph_objects as go

    parser = argparse.ArgumentParser(description="Time series viewer. Run in login session.")
    parser.add_argument("-id", type=str, required=True, help="The model ID to recover and plot series and model results.")
    parser.add_argument("-p", "--path", type=str, required=False, help="Path where the model was saved.", default='')
    parser.add_argument("--vis", action=argparse.BooleanOptionalAction, required=False, help="Open interactive viewer.", default=True)
    parser.add_argument("--save", action=argparse.BooleanOptionalAction, required=False, help="Save image as png.", default=False)
    args = parser.parse_args()
    
    model = recover(origID=args.id, origpath=args.path, newID=None, newpath='')
    nT = model.network.nT

    print('Computing predictions...')
    predictions = model.predict(origID=None, path=args.path, shots=None, select_param='best')
    wout = model.wout
    norm_factor = model.norm_factor

    (times_x_tr, times_y_tr, _, _, _, 
    times_x_val, times_y_val, _, _, _, 
    times_x_tst, times_y_tst, _, _, _, 
    times_x_slided, times_y_slided, _, _, _) = predictions

    total_timesteps = len(times_x_tr.flatten()) + len(times_x_val.flatten()) + len(times_x_tst.flatten())
    xticks_separation = max(nT,total_timesteps//150)

    print('Loading plot...')

    fig = go.Figure()

    fig = plot_series_from_data(fig=fig,data=predictions,wout=wout,norm_factor=norm_factor)

    # --- Configuración del Layout (Título y Ejes) ---
    fig.update_layout(
        width=2000,
        height=500,
        title=dict(text='Reference series and predictions', x=0.5),
        xaxis=dict(title="time", tickmode='linear', dtick=xticks_separation, rangemode="nonnegative"),
        yaxis=dict(range=[-1,1]),
        #yaxis_title="value",
        #hovermode="x unified" # better user experience with interactivity
        hovermode=False,
    )

    if args.vis:
        fig.show() # Muestra la figura
    if args.save:
        fig.write_image(f'tra{args.id}.png', scale=10)