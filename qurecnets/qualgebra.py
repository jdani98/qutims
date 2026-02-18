# -*- coding: utf-8 -*-
"""
 Title: QUantum ALGEBRA
 Description: this is a python module which contains several common quantum states, gates to
 build quantum gate-based circuits and operations over quantum matrices. Fully based in JAX.

Created (current version) 22/01/2026
@author: jdviqueira

Copyright 2026 José Daniel Viqueira
This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or any later version.
"""

import jax.numpy as jnp


# Quantum states as numpy column vectors
def zero():
    # zero state |0>
    return jnp.array([[1.],[0.]], dtype=jnp.complex64)

def one():
    # one state |1>
    return jnp.array([[0.],[1.]], dtype=jnp.complex64)

def plus():
    # plus state |+> = (|0>+|1>)/√2
    return (1./jnp.sqrt(2.))*jnp.array([[1.],[1.]], dtype=jnp.complex64)

def minus():
    # minus state |-> = (|0>-|1>)/√2
    return (1./jnp.sqrt(2.))*jnp.array([[1.],[-1.]], dtype=jnp.complex64)


# Quantum gates as numpy matrices
def H():
    # Hadamard gate
    m = (1./jnp.sqrt(2.))*jnp.array([[1,1],[1,-1]], dtype=jnp.complex64)
    return m

def X():
    # NOT 1-qubit gate
    m = jnp.array([[0.,1.],[1.,0.]], dtype=jnp.complex64)
    return m

def Rx(th):
    # Rotation around X-axis of Bloch sphere for 1 qubit
    m = jnp.array([[jnp.cos(th/2.),-1.j*jnp.sin(th/2)],[-1.j*jnp.sin(th/2),jnp.cos(th/2.)]], dtype=jnp.complex64)
    return m

def Ry(th):
    # Rotation around Y-axis of Bloch sphere for 1 qubit
    m = jnp.array([[jnp.cos(th/2.),-jnp.sin(th/2)],[jnp.sin(th/2),jnp.cos(th/2.)]], dtype=jnp.complex64)
    return m

def Rz(th):
    # Rotation around Z-axis of Bloch sphere for 1 qubit
    m = jnp.array([[jnp.cos(th/2.)-1.j*jnp.sin(th/2.),0],[0,jnp.cos(th/2.)+1.j*jnp.sin(th/2.)]], dtype=jnp.complex64)
    return m

def U(th,ph,la):
    # General U3 1-qubit gate
    m = jnp.array([[jnp.cos(th/2.),                             -(jnp.cos(la)+1.j*jnp.sin(la))*jnp.sin(th/2.)],
                  [(jnp.cos(ph)+1.j*jnp.sin(ph))*jnp.sin(th/2.), (jnp.cos(la+ph)+1.j*jnp.sin(la+ph))*jnp.cos(th/2.)]], dtype=jnp.complex64)
    return m

def I():
    # Identity gate
    return jnp.array([1.,0.],[0.,1.], dtype=jnp.complex64)


# Operations over quantum matrices
def hermitian(m):
    #defining hermitian conjugate if an operator
    return m.conj().T