# -*- coding: utf-8 -*-

"""
 Title: TOOLS FOR PLOTTING QUANTUM RECURRENT NEURAL NETWORK CIRCUIT.
 Description: .

Modified 20/02/2026. Original created on 12/01/2026
@author: jdviqueira

Copyright 2026 José Daniel Viqueira
This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or any later version.
"""

import plotly.graph_objects as go
import numpy as np

def schedule_gates(gate_list, num_qubits):
    """ Function for gate ordering and correct appearance.
    """
    qubit_time = [0] * num_qubits
    layers = []

    for gate in gate_list:
        g_type = gate.get('gate', '').upper()
        
        if g_type == 'BARRIER':
            qubits = list(range(num_qubits))
        elif g_type == 'MEASURE':
            qubits = [gate['qubit']]
        elif 'qubits' in gate:
            qubits = gate['qubits']
        elif 'qubit' in gate:
            qubits = [gate['qubit']]
        elif 'control' in gate and 'target' in gate:
            qubits = [gate['control'], gate['target']]
        else:
            qubits = []

        qubits = [q for q in qubits if 0 <= q < num_qubits]
        if not qubits:
            continue

        if g_type == 'BARRIER':
            t = max(qubit_time)
            target_time = t + 1
            for i in range(num_qubits):
                qubit_time[i] = target_time
        else:
            t = max(qubit_time[q] for q in qubits)
            target_time = t + 1
            for q in qubits:
                qubit_time[q] = target_time

        while len(layers) < target_time:
            layers.append([])
        layers[target_time - 1].append(gate)

    return layers


def draw_quantum_circuit(fig, num_qubits, gate_list, trace_color='black', classical_reg=True):
    """ Update plotly Figure with circuit's graphs.
    """
    fig = go.Figure()
    
    def get_y(q_idx):
        return (num_qubits - 1) - q_idx

    # Schedule with correct ordering and barrier sync
    layers = schedule_gates(gate_list, num_qubits)
    num_layers = len(layers)

    # 1. Qubit wires
    for i in range(num_qubits):
        y = get_y(i)
        fig.add_trace(go.Scatter(
            x=[0, 2*num_layers + 1], y=[y, y],
            mode='lines', line=dict(color=trace_color, width=1.5),
            showlegend=False, hoverinfo='none'
        ))
        fig.add_annotation(x=-0.2, y=y, text=f"q{i}", showarrow=False, 
                           font=dict(size=14), xanchor='right')

    # 2. Classical register
    c_y_base = -1.2
    if classical_reg:
        for offset in [-0.02, 0.02]:
            fig.add_trace(go.Scatter(
                x=[0, num_layers + 1], y=[c_y_base + offset, c_y_base + offset],
                mode='lines', line=dict(color=trace_color, width=1),
                showlegend=False, hoverinfo='none'
            ))
        fig.add_annotation(x=-0.2, y=c_y_base, text="C", showarrow=False, 
                           font=dict(size=14), xanchor='right')

    # 3. Draw gates
    x_minspacing = 0.15
    x_spacings = []
    for layer_idx, layer in enumerate(layers):
          # or 0.8, 1.0, etc.
        

        x_poss = []
        for gate in layer:
            g_type = str(gate.get('gate', '')).upper()
            label = str(gate.get('label', g_type))

            if g_type in ['BARRIER', 'MEASURE', 'SWAP']:
                x_poss.append(x_minspacing/2)
            elif g_type in ['CNOT', 'CZ']:
                x_poss.append(x_minspacing/2+0.2)
            else:
                box_width = max(0.6, len(label) * 0.07)
                x_poss.append((x_minspacing + box_width) / 2)

        hw = max(x_poss)
        x_pos = sum(x_spacings)+hw
        x_spacings.append(2*hw)

        for gate in layer:
            g_type = str(gate.get('gate', '')).upper()
            label = str(gate.get('label', g_type))
            fill = gate.get('fillcolor', 'white')
            line_c = gate.get('color', trace_color)

            box_width = max(0.6, len(label) * 0.07)
            hw = box_width / 2

            if g_type == 'BARRIER':

                fig.add_trace(go.Scatter(
                    x=[x_pos, x_pos], y=[get_y(num_qubits-1)-0.4, get_y(0)+0.4],
                    mode='lines', line=dict(color='gray', width=1.5, dash='dash'),
                    showlegend=False))

            elif g_type == 'MEASURE':
                q = gate['qubit']
                y = get_y(q)
                fig.add_shape(type="rect", x0=x_pos-0.3, y0=y-0.3, x1=x_pos+0.3, y1=y+0.3,
                              line=dict(color=line_c, width=1.5), fillcolor=fill)
                theta = np.linspace(np.pi, 0, 30)
                fig.add_trace(go.Scatter(x=x_pos + 0.18*np.cos(theta), y=y - 0.1 + 0.15*np.sin(theta),
                                         mode='lines', line=dict(color=line_c, width=1.5), showlegend=False))
                fig.add_trace(go.Scatter(x=[x_pos, x_pos + 0.12], y=[y - 0.1, y + 0.15],
                                         mode='lines', line=dict(color=line_c, width=2), showlegend=False))
                
                if classical_reg:
                    for off in [-0.015, 0.015]:
                        fig.add_trace(go.Scatter(x=[x_pos+off, x_pos+off], y=[y-0.3, c_y_base],
                                                 mode='lines', line=dict(color=line_c, width=1), showlegend=False))
                    fig.add_trace(go.Scatter(x=[x_pos], y=[c_y_base], mode='markers',
                                             marker=dict(color=line_c, size=6), showlegend=False))

            elif g_type == 'SWAP':
                y1, y2 = get_y(gate['control']), get_y(gate['target'])
                fig.add_trace(go.Scatter(x=[x_pos, x_pos], y=[y1, y2], mode='lines', line=dict(color=line_c, width=1.2), showlegend=False))
                for y_c in [y1, y2]:
                    fig.add_trace(go.Scatter(x=[x_pos], y=[y_c], mode='markers',
                                             marker=dict(symbol='x-thin', size=12, color=line_c, line=dict(width=2)), showlegend=False))

            elif 'control' in gate:
                ctrl_y = get_y(gate['control'])
                tgt_y = get_y(gate['target'])
                fig.add_trace(go.Scatter(x=[x_pos, x_pos], y=[ctrl_y, tgt_y], mode='lines', line=dict(color=line_c, width=1.2), showlegend=False))
                fig.add_trace(go.Scatter(x=[x_pos], y=[ctrl_y], mode='markers', marker=dict(color=line_c, size=10), showlegend=False))
                
                if g_type == 'CNOT':
                    fig.add_trace(go.Scatter(x=[x_pos], y=[tgt_y], mode='markers', 
                                             marker=dict(symbol='circle-open', size=20, color=line_c, line=dict(width=1.5)), showlegend=False))
                    fig.add_trace(go.Scatter(x=[x_pos-0.12, x_pos+0.12], y=[tgt_y, tgt_y], mode='lines', line=dict(color=line_c, width=1.5), showlegend=False))
                    fig.add_trace(go.Scatter(x=[x_pos, x_pos], y=[tgt_y-0.12, tgt_y+0.12], mode='lines', line=dict(color=line_c, width=1.5), showlegend=False))
                elif g_type == 'CZ':
                    fig.add_trace(go.Scatter(x=[x_pos], y=[tgt_y], mode='markers', marker=dict(color=line_c, size=10), showlegend=False))
                else:
                    fig.add_shape(type="rect", x0=x_pos-hw, y0=tgt_y-0.3, x1=x_pos+hw, y1=tgt_y+0.3,
                                  line=dict(color=line_c, width=1.5), fillcolor=fill)
                    fig.add_annotation(x=x_pos, y=tgt_y, text=label, showarrow=False, font=dict(color=line_c))

            else:
                qs = gate.get('qubits', [gate.get('qubit')])
                ys = [get_y(q) for q in qs]
                y_min, y_max = min(ys), max(ys)
                fig.add_shape(type="rect", x0=x_pos-hw, y0=y_min-0.35, x1=x_pos+hw, y1=y_max+0.35,
                              line=dict(color=line_c, width=1.5), fillcolor=fill)
                fig.add_annotation(x=x_pos, y=(y_min + y_max)/2, text=label, showarrow=False, font=dict(color=line_c))

    fig.update_layout(
        plot_bgcolor='white',
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-0.5, num_layers + 0.5]),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[c_y_base - 0.7, num_qubits]),
        margin=dict(l=60, r=20, t=30, b=30),
        width=200 + 80 * num_layers,
        height=150 + 50 * num_qubits
    )
    
    return fig



# def main():
#     import sys
#     import argparse

#     from qurecnets.networks import EMCNet, emcParameters
#     from qurecnets.unilayers import encodeP2, CZladder2p1
#     from qurecnets.lossfs import mse, rmse, capacity, PearsonsCorrelation
#     from qurecnets.outlayers import expectZ
#     from qurecnets.modelling import Model, recover, prepare_data, prepare_testdata

#     import jax.numpy as jnp

#     from tools.plot_series import plot_series_from_data
#     import plotly.graph_objects as go

#     parser = argparse.ArgumentParser(description="Quantum circuit viewer. Run in login session.")
#     parser.add_argument("-id", type=str, required=True, help="The model ID to recover and plot the circuit with the solution parameters.")
#     parser.add_argument("-p", "--path", type=str, required=False, help="Path where the model was saved.")
#     args = parser.parse_args()
    
#     model = recover(origID=args.id, origpath=args.path, newID=None, newpath='')

#     network = model.network
#     encoder_circ = network.encoder.get_instructions_sequence()
#     evolver_circ = network.evolver.get_instructions_sequence()
#     outlayer_circ = network.outlayer.get_instructions_sequence()

#     # TODO: join instructions sequences in a single list called circuit.

#     fig = go.Figure()
#     fig = draw_quantum_circuit(fig, 3, circuit)
#     fig.show()