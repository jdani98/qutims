# -*- coding: utf-8 -*-

"""
 Title: OUTput LAYERS.
 Description: This module contains the class to compute the Z-expectation values with and without sampling noise, after having computed the probabilities of measurement in the QRNN circuit.

Created (current version) 23/01/2026
@author: jdviqueira

Copyright 2026 José Daniel Viqueira
This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or any later version.
"""

import jax
import jax.numpy as jnp
from jax.tree_util import register_pytree_node_class
from typing import Union


class outOperator:
    def __init__(self, nE:int, shots:int=0, shot_rng:Union[int, jax.Array,None]=None, par_rng:Union[int, jax.Array,None]=None):
        self.nE = nE
        self.NE = 2**nE

        self.shots = shots

        if isinstance(shot_rng,int): shot_rng = jax.random.key(shot_rng)
        if isinstance(shot_rng,type(None)): shot_rng = jax.random.key(0)
        if isinstance(par_rng,int): par_rng  = jax.random.key(par_rng)
        if isinstance(shot_rng,type(None)): par_rng = jax.random.key(0)
        self.shot_rng = shot_rng
        self.par_rng  = par_rng

        self.info = {}


@register_pytree_node_class
class expectZ(outOperator):
    """Class to evaluate Z-expectation value each time step after QRNN emulator methods emulates and returns the probabilities of measurement plus (optionally) a bias.
    """

    def __init__(self, nE:int, bias:bool=True,shots:int=0, shot_rng:Union[int, jax.Array, None]=None, par_rng:Union[int, jax.Array, None]=None):
        """Class constructor for the CZladder2p1 ansatz.

        Args:
            nE (int): Number of entangled qubits.
            bias (bool, optional): If True, the output layer will add a bias to the Z-expectation value. Defaults to True.
            shots (int, optional): Number of shots for simulated sampling noise. Defaults to 0.
            shot_rng (Union[int, jax.Array], optional): seed or random generator for sampling noise. Defaults to None (then, initial key is 0).
            par_rng (Union[int, jax.Array], optional):  seed or random generator for random parameter initialization. Defaults to None (then, initial key is 0).
        """
        super().__init__(nE, shots, shot_rng, par_rng)

        ARGS = dict(locals())
        ARGS.pop('self', None)
        ARGS.pop('__class__', None)

        self.bias = bias

        flips = jnp.array([1,-1])
        for _ in range(self.nE-1):
            flips = jnp.kron(flips, jnp.array([1,-1]))
        self.flips = jnp.array(flips)

        if self.bias:
            self.Nparams = 1
        else:
            self.Nparams = 0

        # ATTRS = {'bias': str(self.bias), 'shots': shots, 'shot_rng': shot_rng.__repr__(), 'par_rng': par_rng.__repr__()}
        # self.info |= {'_name_': self.__class__.__name__, '_attrs_': ATTRS}

        self.info |= {'_class_': self.__class__.__name__, '_args_': ARGS}
    


    def __call__(self, theta:jnp.ndarray, probs:jnp.ndarray, shots:Union[int,None]=None, shot_rng:Union[int, jax.Array]=None):
        """Compute Z-expectation value.

        Args:
            theta (jax.numpy.ndarray): Parameters of the QRNN emulator. shape (nT,NE)
            probs (jax.numpy.ndarray): Probabilities of measurement every time step after QRNN emulation. shape (nT,NE)
            shots (Union[int,None], optional): Number of shots for simulated sampling noise. Defaults to None.
                                               If None, the number is defined in the constructor; else, the argument value is considered.
            shot_rng (Union[int, jax.Array, None], optional): seed or random generator for sampling noise. Defaults to None.
                                                              If None, the number is defined in the constructor; else, the argument value is considered.
        Returns:
            jax.numpy.ndarray: Z-expectation value for time in nT time steps.
        """
        
        if shots==None: shots = self.shots
        if shot_rng==None: shot_rng = self.shot_rng
        if type(shot_rng) is int: shot_rng = jax.random.key(shot_rng)

        if not self.bias:
            bias = 0.
        else:
            bias = theta[0]

        expZ = jnp.dot(probs,self.flips).T

        if not shots:
            return expZ + bias
        if shots:
            sZ = jnp.sqrt((1.-expZ*expZ)/shots)
            return expZ+jax.random.normal(shot_rng)[0]*sZ  + bias
        
    

    def outParameters_to_array(self, theta:jnp.ndarray):
        """Convert the output layer parameters to a numpy array.

        Args:
            theta (jax.numpy.ndarray): Numpy array of parameters.
        Returns:
            jax.numpy.ndarray: flattened parameters array.
        """
        return theta

    

    def array_to_outParameters(self, theta:jnp.ndarray):
        """Convert a numpy array to the output layer parameters.

        Args:
            theta (jax.numpy.ndarray): Numpy array of parameters.
        Returns:
            jax.numpy.ndarray: Output layer parameters as numpy array.
        """

        return theta
    


    def getRndParameters(self, par_rng:Union[int,jax.Array,None]=None):
        """Get random parameters for the output layer.

        Args:
            par_rng (Union[int,jax.numpy.random.Generator], optional): seed or random generator for sampling noise. Defaults to None.
                                                                             If None, the number is defined in the constructor; else, the argument value is considered.
        Returns:
            jax.numpy.array: Random parameters for the output layer.
        """

        if par_rng==None: par_rng = self.par_rng
        if type(par_rng) is int: par_rng = jax.random.key(par_rng)
        
        if self.bias:
            return jax.random.uniform(par_rng, 1)
        else:
            return jnp.array([])
    

    def tree_flatten(self):
        children = (self.Nparams,self.info,)
        aux_data = (self.nE,self.NE,self.shots,self.shot_rng,self.par_rng,)
        return (children,aux_data)
    
    @classmethod
    def tree_unflatten(cls,aux_data,children):
        Nparams,info=children
        obj=cls(*aux_data)
        obj.Nparams=Nparams
        obj.info=info
        return obj
    

    #deprecated
    # def deriv_ana(self, theta:np.ndarray, probs:np.ndarray, ish:int, shots:Union[int,None]=None, shot_rng:Union[int,None]=None):
    #     """Analytical derivative of the Z-expectation value with respect to the output layer parameters.

    #     Args:
    #         theta (numpy.array): Parameters of the QRNN emulator. shape (nT,NE)
    #         probs (numpy.array): Probabilities of measurement every time step after QRNN emulation. shape (nT,NE)
    #         ish (int): Index of the output layer parameter to compute the derivative.
    #         shots (Union[int,None]): Number of shots for simulated sampling noise.
    #         shot_rng (Union[int,None], optional): seed or random generator for sampling noise. Defaults to None.
    #                                               If None, the number is defined in the constructor; else, the argument value is considered.

    #     Returns:
    #         numpy.array: Derivative of the Z-expectation value with respect to the output layer parameters.
    #     """

    #     if not self.bias:
    #         return np.zeros((0,len(probs)), dtype=np.float64)
        
    #     else:
    #         return list(np.ones(len(probs), dtype=np.float64))