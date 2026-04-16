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


_default_key = jax.random.PRNGKey(0)


class outOperator:
    def __init__(self, nE:int, shots:int=0):
        self.nE = nE
        self.NE = 2**nE

        self.shots = shots

        self.info = {}


@register_pytree_node_class
class expectZ(outOperator):
    """Class to evaluate Z-expectation value each time step after QRNN emulator methods emulates and returns the probabilities of measurement plus (optionally) a bias.
    """

    def __init__(self, nE:int, bias:bool=True,shots:int=0):
        """Class constructor for the expectZ class.

        Args:
            nE (int): Number of entangled qubits.
            bias (bool, optional): If True, the output layer will add a bias to the Z-expectation value. Defaults to True.
            shots (int, optional): Number of shots for simulated sampling noise. Defaults to 0.
        """
        super().__init__(nE, shots)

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
    


    def __call__(self, theta:jnp.ndarray, probs:jnp.ndarray, shots:Union[int,None]=None, shot_key:jax.Array=_default_key):
        """Compute Z-expectation value.

        Args:
            theta (jax.numpy.ndarray): Trainable bias. shape (1,).
            probs (jax.numpy.ndarray): Probabilities of measurement every time step after QRNN emulation. shape (nT,NE)
            shots (Union[int,None], optional): Number of shots for simulated sampling noise. Defaults to None.
                                               If None, the number is defined in the constructor; else, the argument value is considered.
            shot_key (jax.Array, optional): key for sampling noise. Defaults to jax.random.PRNGKey(0).
        Returns:
            jax.numpy.ndarray, jax.Array: Z-expectation value for time in nT time steps, random key.
        """
        
        if shots==None: shots = self.shots

        if not self.bias:
            bias = 0.
        else:
            bias = theta[0]

        expZ = jnp.dot(probs,self.flips).T

        if shots==0:
            return expZ + bias, shot_key
        if shots>0:
            sZ = jnp.sqrt((1.-expZ*expZ)/shots)
            shot_key, subkey = jax.random.split(shot_key)
            return expZ+jax.random.normal(shot_key)*sZ  + bias, shot_key
        
    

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
    


    def getRndParameters(self, par_key:jax.Array=_default_key):
        """Get random parameters for the output layer.

        Args:
            par_key (jax.Array, optional): seed or random generator for sampling noise. Defaults to jax.random.PRNGKey(0).
        Returns:
            jax.numpy.ndarray: Random parameters for the output layer.
        """

        par_key, subkey = jax.random.split(par_key)
        
        if self.bias:
            return jax.random.uniform(subkey, 1), par_key
        else:
            return jnp.array([]), par_key
    

    def tree_flatten(self):
        children = (self.NE,self.Nparams,self.flips, self.info,)
        aux_data = dict(nE=self.nE,bias=self.bias,shots=self.shots,)
        return (children,aux_data)

    @classmethod
    def tree_unflatten(cls,aux_data,children):
        NE,Nparams,flips,info=children
        obj=cls(**aux_data)
        obj.NE=NE
        obj.Nparams=Nparams
        obj.flips=flips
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



@register_pytree_node_class
class prob00(outOperator):
    """Class to evaluate probability of measuring 0 in the first qubit each time step after QRNN emulator methods emulates and returns the probabilities of measurement plus (optionally) a bias.
    """

    def __init__(self, nE:int, bias:bool=True,shots:int=0):
        """Class constructor for the expectZ class.

        Args:
            nE (int): Number of entangled qubits.
            bias (bool, optional): If True, the output layer will add a bias to the Z-expectation value. Defaults to True.
            shots (int, optional): Number of shots for simulated sampling noise. Defaults to 0.
        """
        super().__init__(nE, shots)

        ARGS = dict(locals())
        ARGS.pop('self', None)
        ARGS.pop('__class__', None)

        self.bias = bias

        if self.bias:
            self.Nparams = 1
        else:
            self.Nparams = 0

        # ATTRS = {'bias': str(self.bias), 'shots': shots, 'shot_rng': shot_rng.__repr__(), 'par_rng': par_rng.__repr__()}
        # self.info |= {'_name_': self.__class__.__name__, '_attrs_': ATTRS}

        self.info |= {'_class_': self.__class__.__name__, '_args_': ARGS}
    


    def __call__(self, theta:jnp.ndarray, probs:jnp.ndarray, shots:Union[int,None]=None, shot_key:jax.Array=_default_key):
        """Compute p(q0=0).

        Args:
            theta (jax.numpy.ndarray):  Trainable bias. shape (1,).
            probs (jax.numpy.ndarray): Probabilities of measurement every time step after QRNN emulation. shape (nT,NE)
            shots (Union[int,None], optional): Number of shots for simulated sampling noise. Defaults to None.
                                               If None, the number is defined in the constructor; else, the argument value is considered.
            shot_key (jax.Array, optional): key for sampling noise. Defaults to jax.random.PRNGKey(0).
        Returns:
            jax.numpy.ndarray, jax.Array: Probability of 0 in the first qubit for time in nT time steps, random key.
        """

        probs_nT, probs_NE = probs.shape
        assert probs_NE==self.NE, "probs' second dimension must be 2**nE=NE"
        
        if shots==None: shots = self.shots

        if not self.bias:
            bias = 0.
        else:
            bias = theta[0]

        p0_q0 = jnp.sum(probs[:,:self.NE//2], axis=1)

        if shots==0:
            return p0_q0, shot_key
        if shots>0:
            samples = jax.random.binomial(shot_key, count=shots, p=p0_q0)
            return samples/shots, shot_key
        
    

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
    


    def getRndParameters(self, par_key:jax.Array=_default_key):
        """Get random parameters for the output layer.

        Args:
            par_key (jax.Array, optional): seed or random generator for sampling noise. Defaults to jax.random.PRNGKey(0).
        Returns:
            jax.numpy.ndarray: Random parameters for the output layer.
        """

        par_key, subkey = jax.random.split(par_key)
        
        if self.bias:
            return jax.random.uniform(subkey, 1), par_key
        else:
            return jnp.array([]), par_key
    


    def tree_flatten(self):
        children = (self.NE,self.Nparams,self.info,)
        aux_data = dict(nE=self.nE,bias=self.bias,shots=self.shots,)
        return (children,aux_data)

    @classmethod
    def tree_unflatten(cls,aux_data,children):
        NE,Nparams,info=children
        obj=cls(**aux_data)
        obj.NE=NE
        obj.Nparams=Nparams
        obj.info=info
        return obj