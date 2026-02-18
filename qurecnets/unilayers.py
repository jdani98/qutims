# -*- coding: utf-8 -*-

"""
 Title: UNItary LAYERS for circuit's inner operations.
 Description: Operator model classes for encoding and evolution. Includes ansatz with linear and multiqubit entanglement, and encoding, both with 2- and 3-parameter rotation gate groups.

Created (current version) 22/01/2026
@author: jdviqueira

Copyright 2026 José Daniel Viqueira
This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or any later version.
"""

import jax
import jax.numpy as jnp
from jax.tree_util import register_pytree_node_class
from functools import partial, reduce
from typing import Union
from qurecnets.qualgebra import Rx,Ry,Rz




class encoderUnitary:
    def __init__(self,nE:int):
        self.nE = nE
        self.NE = 2**nE
        #self.info = {'__class__': str(self.__class__), '__dict__': copy.deepcopy({key:item for key,item in self.__dict__.items() if key != '__dict__'})}
        self.info = {}


class evolverUnitary:
    def __init__(self,nE:int,nM:int):
        self.nE = nE
        self.nM = nM
        self.NE = 2**nE
        self.NM = 2**nM
        #self.info = {'__class__': str(self.__class__), '__dict__': copy.deepcopy({key:item for key,item in self.__dict__.items() if key != '__dict__'})}
        self.info = {}


@register_pytree_node_class
class CZladder2p1(evolverUnitary):

    def __init__(self, nE:int, nM:int, nL:int=1):
        """Class constructor for the CZladder2p1 ansatz.

        Args:
            nE (int): Number of qubits in register E (Exchange).
            nM (int): Number of qubits in register M (Memory).
            nL (int): Number of layers in the ansatz.
        """
        
        super().__init__(nE, nM)

        ARGS = dict(locals())
        ARGS.pop('self', None)
        ARGS.pop('__class__', None)

        self.nL = nL

        self.Nparams = 2*(self.nE+self.nM)*self.nL + self.nE
        #self.info = {'name': 'CZladder2p1', 'nL': self.nL, 'Nparams': self.Nparams}

        base = [[1,1],[1,-1]]
        csign = [1,1]
        for _ in range(self.nE+self.nM-1):
            csign = [base[i%2][j]*item for i,item in enumerate(csign) for j in range(2)]
        self.csign = jnp.array(csign)
        
        #ATTRS = {'nE': nE, 'nM': nM, 'nL': nL}
        
        self.info |= {'_class_': self.__class__.__name__, '_args_': ARGS}
    


    def __call__(self,theta:jnp.ndarray,tensor:bool=True):
        """Multilayer Hardware-efficient ansatz. Rotation gates are in 2-parameters groups, |Rx|-|Rz|.
        A layer consists of rotations and a ladder of controlled-Z (CZ) gates. A final layer of Rx is applied before reg. E measurement.
        This class must be inherited by or with emc.emulator class.

        Args:
            theta (jax.numpy.ndarray): trainable parameters. Order: parameters fill the pairs |Rx|-|Rz| in order, first the Rx and then the Rz. Then, the qubits from above.
                                       Finally, they fill the layers in order. First 'encode_Nparams' are not used here but are reserved for encoding.
                                       Accepts both flattened and unravelled form. If flattened, length must be (2*nL*(nE+nM)+nE), else, shape must be (nL+1,nE+nM,2) and 
                                       elements [nL,nE:,:] and [nL,:nE,1] are not involved.
            tensor (bool): return tensor or matrix representation of evolver operator U. Defaults to True, meaning that the output shape is (nE,nM,nE,nM).

        Returns:
            jax.numpy.ndarray: 4-rank (or 2-rank) tensor operator for evolution of the quantum state.
        """

        theta_ur = jnp.zeros((self.nL+1,self.nE+self.nM,2)) # theta_unravelled

        if theta.ndim == 1:
            theta_ur = theta_ur.at[:self.nL,:,:].set(theta[:-self.nE].reshape((self.nL,self.nE+self.nM,2)))
            theta_ur = theta_ur.at[self.nL,:self.nE,0].set(theta[-self.nE:])
        #theta_inner, theta_outl = theta
        else:
            theta_ur = theta

        def U2(sub_thetas):
            # 2-parameter rotation operator
            Uo = Rz(sub_thetas[1])@Rx(sub_thetas[0])
            return Uo

        def make_layer_op(layer_params):
            #@Gemini Parallelize U2 creation over all qubits at once
            gates = jax.vmap(U2)(layer_params)
            # Combine all 2x2 gates into the full operator via Kronecker product
            # reduce is efficient here because we assume n is small (<20)
            return reduce(jnp.kron, gates)
        
        # Process LAYER 0 (initial)
        Uem = make_layer_op(theta_ur[0])
        Ut = self.csign[:,None]*Uem #By default, an array of shape (N,) will try to broadcast across the last dimension (the columns). To force it to multiply across the rows, you need to change csign to a column vector with shape (N, 1).

        # Process LAYERS from 1 to nL
        # We use lax.scan for efficiency, carrying 'Ut' through the layers
        def scan_body(carry_Ut, layer_params):
            U_layer = make_layer_op(layer_params)
            U_entangled = self.csign[:,None] * U_layer
            new_Ut = jnp.dot(U_entangled, carry_Ut)
            return new_Ut, None
        
        if self.nL > 1:
            # Iterate over theta_ur from index 1 to -1
            Ut, _ = jax.lax.scan(scan_body, Ut, theta_ur[1:-1])
        
        # Rotations pre-measurement
        gatese = jax.vmap(Rx)(theta_ur[self.nL,:self.nE,0])
        Ue = reduce(jnp.kron,gatese)

        # Kronecker with Identity for Reg M
        Uf = jnp.kron(Ue, jnp.eye(self.NM))

        # Final Operator
        Ut = jnp.dot(Uf, Ut)

        if not tensor:
            return Ut

        return Ut.reshape(self.NE, self.NM, self.NE, self.NM).transpose(2,0,1,3)
    


    def array_to_evolverParameters(self, theta: jnp.ndarray) -> jnp.ndarray:
        """Convert a numpy flat array of parameters to the format required by the __call__ method.

        Args:
            theta (jax.numpy.ndarray): Flat list or numpy array of parameters.
        Returns:
            jax.numpy.ndarray: A tuple containing two lists: inner parameters and outer parameters.
        """

        theta_ur = jnp.zeros((self.nL+1,self.nE+self.nM,2))
        theta_ur = theta_ur.at[:self.nL,:,:].set(theta[:-self.nE].reshape(self.nL,self.nE+self.nM,2))
        theta_ur = theta_ur.at[self.nL,:self.nE,0].set(theta[-self.nE:])

        return theta_ur



    def evolverParameters_to_array(self, theta: jnp.ndarray) -> jnp.ndarray:
        """Convert an object with the format required by the __call__ method to a numpy flat array.

        Args:
            theta (list or np.ndarray): Flat list or numpy array of parameters.

        Returns:
            tuple: A tuple containing two lists: inner parameters and outer parameters.
        """

        return jnp.concatenate([theta[:self.nL,:,:].flatten(),theta[self.nL,:self.nE,0]])
    


    def getRndParameters(self, par_rng: Union[int, jax.Array] = 0) -> jnp.ndarray:
        """Generate random parameters for the ansatz.

        Args:
            par_rng (Union[int, np.random.Generator, None], optional): Random seed for reproducibility. Defaults to None.

        Returns:
            jax.numpy.ndarray: Randomly generated parameters for the ansatz.
        """
        if not isinstance(par_rng, jax.Array): par_rng = jax.random.key(par_rng)

        par_rng, key = jax.random.split(par_rng)
        theta_inner = jax.random.uniform(key, (self.nL, self.nE + self.nM, 2))
        par_rng, key = jax.random.split(par_rng)
        theta_outl = jax.random.uniform(key, self.nE)

        theta_ur = jnp.zeros((self.nL+1,self.nE+self.nM,2))
        theta_ur = theta_ur.at[:self.nL,:,:].set(theta_inner)
        theta_ur = theta_ur.at[self.nL,:self.nE,0].set(theta_outl)

        return theta_ur
    

    def tree_flatten(self):
        children = (self.NE,self.NM,self.Nparams,self.csign,self.info,)
        aux_data = (self.nE,self.nM,self.nL,)
        return (children,aux_data)
    
    @classmethod
    def tree_unflatten(cls,aux_data,children):
        NE,NM,Nparams,csign,info = children
        obj = cls(*aux_data)
        obj.NE=NE
        obj.NM=NM
        obj.Nparams=Nparams
        obj.csign=csign
        obj.info=info
        return obj


    #deprecated:
    # def getShiftedParameters(self, theta: list, ish: int, shift: float) -> list:
    #     """Get shifted parameters for the evolver unitary, when a single index is given and theta is in the emcParameter format.

    #     Args:
    #         theta (list): Parameters to be shifted.
    #         ish (int): Index of the parameter to be shifted.
    #         shift (float): Shift value.

    #     Returns:
    #         np.ndarray: Shifted parameters.
    #     """
    #     operator_index = ish//(2*(self.nE+self.nM)*self.nL)
    #     inner_index =  ish%(2*(self.nE+self.nM)*self.nL)
    #     if operator_index == 0:
    #         theta_sub = np.copy(theta[0])
    #         layer_index = inner_index//(2*(self.nE+self.nM))
    #         qubit_index = (inner_index%(2*(self.nE+self.nM)))//2
    #         group_index = ish % 2
    #         theta_sub[layer_index][qubit_index][group_index] += shift
    #         return [theta_sub, theta[1]]
    #     if operator_index == 1:
    #         theta_sub = np.copy(theta[1])
    #         theta_sub[inner_index] += shift
    #         return [theta[0], theta_sub]
    

    #deprecated:
    # def get_instructions_sequence(self, theta_str:Union[list,None], theta_color:Union[list,None]):
    #     """ Get sequence of instructions for circuit drawing.
        
    #     Args:
    #         theta_str (Union[list,None]): Strings of parameters to fill in the circuit with format emcParameters of CZladder2p1. Defaults to None.
    #         theta_color (Union[list,None]): Strings of color to fill in the circuit boxes with format emcParameters of CZladder2p1. Defaults to None.

    #     Return:
    #         list: Flat sequence to draw the circuit.
    #     """

    #     theta_str_inner, theta_str_outl = theta_str
    #     theta_color_inner, theta_color_outl = theta_color

    #     sequence = []

    #     n_qubits = self.nE + self.nM
    #     gates = [r'R_x',r'R_z']

    #     if theta_str is None:
    #         theta_str_inner = np.full((self.nL, self.nE + self.nM, 2), '()')
    #         theta_str_outl = np.full(self.nE, '()')
        
    #     if theta_color is None:
    #         theta_color_inner = np.full((self.nL, self.nE + self.nM, 2), "#cfcfcfff")
    #         theta_color_outl = np.full(self.nE, "#cfcfcfff")

    #     for il in range(len(theta_str_inner)):
    #         subsequence = [{'gate': 'U', 'qubits': [i], 'label': gates[j]+':'+theta_str_inner[il,i,j], 'fillcolor': theta_color_inner[il,i,j]} for i in range(n_qubits) for j in [0,1]]
    #         sequence.append(subsequence)
    #         subsequence = [{'gate': 'CZ', 'control': i, 'target': i+1} for i in range(n_qubits-1)]
    #         sequence.append(subsequence)
    #     subsequence = [{'gate': 'U', 'qubits': [i], 'label': gates[0]+':'+theta_str_outl[i], 'fillcolor': theta_color_outl[i]} for i in range(self.nE)]
    #     sequence.append(subsequence)

    #     return sequence


# deprecated:
# class CZme3(evolverUnitary):

#     def __init__(self, nE:int, nM:int, nL:int=1):
#         """Class constructor for the CZladder2p1 ansatz.

#         Args:
#             nE (int): Number of qubits in register E (Exchange).
#             nM (int): Number of qubits in register M (Memory).
#             nL (int): Number of layers in the ansatz.
#         """
#         super().__init__(nE, nM)
#         self.nL = nL
#         self.Nparams = 3*(self.nE+self.nM)*self.nL + 3*self.nE
#         #self.info = {'name': 'CZme3', 'nL': self.nL, 'Nparams': self.Nparams}
#         #local_vars = locals()
#         ATTRS = {'nE': nE, 'nM': nM, 'nL': nL}
#         self.info |= {'class': self.__class__.__name__, 'attrs': ATTRS}

    
#     def __call__(self, theta:Union[np.ndarray,list],tensor:bool=True):
#         """Multilayer high-entanglement (Multi-Entangled) ansatz. Rotation gates are 3-parameters groups |Rx|-|Rz|-|Rx|.
#         A layer consists of rotations and controlled-Z (CZ) gates, entangling every qubit in reg. E with every qubit in reg. M.
#         A final layer of rotations is applied on reg. E qubits before measurement.
#         This class must be inherited by or with emc.emulator class.

#         Args:
#             thetas (numpy.array or list): trainable parameters. Order: parameters fill the groups |Rx|-|Rz|-|Rx| in order, first the Rx, then the Rz and then the second Rx. Then, the qubits from above.
#                                           Finally, they fill the layers in order. First 'encode_Nparams' are not used here but are reserved for encoding.
#             tensor (bool): return tensor or matrix representation of evolver operator U. Defaults to True, meaning that the output shape is (nE,nM,nE,nM).
                                          
#         Returns:
#             numpy.array: 4-rank (or 2-rank) tensor operator for evolution of the quantum state.
#         """
#         theta_inner, theta_outl = theta

#         def U3(sub_thetas):
#             # 3-parameter rotation operator
#             Uo = Rx(sub_thetas[2])@Rz(sub_thetas[1])@Rx(sub_thetas[0])
#             return Uo
        
#         # Ansatz-W-generator. Description: se dm.py.
#         sign0 = [+1,-1]
#         signB = [+1,-1]
#         for i in range(self.nM-1):
#             signB = np.kron(signB,sign0)
#         signA = [+1,-1]
#         for i in range(self.nE-1):
#             signA = np.kron(signA,sign0)
#         idenB = np.array([+1 for i in range(self.NM)])
#         signsB = [idenB,signB]
#         boolsA = np.array([int((1-signi)/2) for signi in signA])
#         csign = np.array([])
#         for it in boolsA:
#             csign = np.concatenate((csign,signsB[it]))
#         # // Create operator to apply over all qubits as first layer
#         Uab  = np.array([[1]])
#         for i in range(self.nE):
#             Uab = np.kron(Uab,U3(theta_inner[0][i]))
#         for i in range(self.nE,self.nE+self.nM):
#             Uab = np.kron(Uab,U3(theta_inner[0][i]))
#         Uabcx = []
#         for csigni,row in zip(csign,Uab):
#             Uabcx += [csigni*row]
#         Ut = np.array(Uabcx)
#         # // Loop to apply full operator as many times as nlayers. Parameters are different for each
#         for li in range(1,self.nL):
#             Uab  = np.array([[1]])
#             for i in range(self.nE):
#                 Uab = np.kron(Uab,U3(theta_inner[li][i]))
#             for i in range(self.nE,self.nE+self.nM):
#                 Uab = np.kron(Uab,U3(theta_inner[li][i]))
#             Uabcx = []
#             for csigni,row in zip(csign,Uab):
#                 Uabcx += [csigni*row]
#             Ut = np.dot(Uabcx, Ut)
#         # // Applying 3-parameter rotations over regA before measurement
#         InB = np.diag([1. for i in range(self.NM)])
#         Ua  = np.array([[1]])
#         for i in range(self.nE):
#             Ua = np.kron(Ua,U3(theta_outl[i]))
#         Uf  = np.kron(Ua,InB)
#         Ut  = np.dot(Uf,Ut)

#         if tensor:
#             return np.array([[Ut[self.NM*i:self.NM*(i+1),self.NM*j:self.NM*(j+1)] for i in range(self.NE)] for j in range(self.NE)]) # U divided!
#         else:
#             return Ut
    


#     def array_to_evolverParameters(self, theta: Union[list, np.ndarray]) -> list:
#         """Convert a list or numpy array of parameters to the format required by the __call__ method.

#         Args:
#             theta (list or np.ndarray): Flat list or numpy array of parameters.

#         Returns:
#             tuple: A tuple containing two lists: inner parameters and outer parameters.
#         """
#         if isinstance(theta, list):
#             theta = np.array(theta)
        
#         theta_inner = theta[:self.Nparams - 3.*self.nE].reshape(self.nL, self.nE + self.nM, 3)
#         theta_outl  = theta[self.Nparams - 3.*self.nE:]

#         return [theta_inner, theta_outl]



#     def evolverParameters_to_array(self, theta: list) -> np.ndarray:
#         """Convert an object with the format required by the __call__ method to a numpy array.

#         Args:
#             theta (list or np.ndarray): Flat list or numpy array of parameters.

#         Returns:
#             tuple: A tuple containing two lists: inner parameters and outer parameters.
#         """

#         inner_params, outer_params = theta
#         return np.concatenate([np.concatenate(inner_params).flatten(), outer_params.flatten()])
    


#     def getRndParameters(self, par_rng: Union[int, np.random.Generator, None] = None) -> list:
#         """Generate random parameters for the ansatz.

#         Args:
#             par_rng (Union[int, np.random.Generator, None], optional): Random generator or seed for reproducibility. Defaults to None.

#         Returns:
#             list: Randomly generated parameters for the ansatz.
#         """
#         if par_rng is not np.random.Generator: par_rng = np.random.default_rng(par_rng)

#         theta_inner = par_rng.random((self.nL, self.nE + self.nM, 3))
#         theta_outl = par_rng.random((self.nE, 3))

#         return [theta_inner, theta_outl]  # TODO: parse to array and fill empties with None or NaN
    


#     def getShiftedParameters(self, theta: np.ndarray, ish: int, shift: float) -> list:
#         """Get shifted parameters for the evolver unitary, when a single index is given and theta is in the emcParameter format.

#         Args:
#             theta (Union[list, np.ndarray]): Parameters to be shifted.
#             ish (int): Index of the parameter to be shifted.
#             shift (float): Shift value.

#         Returns:
#             np.ndarray: Shifted parameters.
#         """
#         layer_index = ish//(3*(self.nE+self.nM))
#         qubit_index = (ish%(3*(self.nE+self.nM)))//3
#         group_index = qubit_index % 3
#         theta_shifted = theta[layer_index][qubit_index][group_index] + shift
#         return theta_shifted



@register_pytree_node_class
class encodeP2(encoderUnitary):

    def __init__(self, nE:int, nx:int=0):
        """Class constructor for the CZladder2p1 ansatz.

        Args:
            nE (int): Number of qubits in register E (Exchange).
            nx (int): Data re-uploading order for each variable. Default is 0, meaning no re-uploading.
        """
        super().__init__(nE)
        self.nx = nx
        self.Nparams = 2*self.nE*self.nx
        ARGS = dict(locals())
        ARGS.pop('self', None)
        ARGS.pop('__class__', None)
        #self.info = {'name': str(self.__class__), 'nx': self.nx, 'Nparams': self.Nparams}
        #local_vars = locals()
        # ATTRS = {'nE': nE, 'nx': nx}
        # self.info |= {'_class_': self.__class__.__name__, '_attrs_': ATTRS}
        self.info |= {'_class_': self.__class__.__name__, '_args_': ARGS}
        


    def __call__(self,xt:jnp.ndarray,theta:jnp.ndarray) -> jnp.ndarray:
        """Encoding ansatz V(xt). Each variable is encoded in a qubit, without entanglement.
        Rotations are 2-parameters groups |Rx|-|Rz|.
        This class must be inherited by or with emc.emulator class.

        Args:
            xt (jax.numpy.ndarray): x_(t) data. tensor with shape (nE,)
            theta (jax.numpy.ndarray): Trainable parameters (all). Order: parameters fill the groups in order, and then by columns acting on different qubits. Finally, layers of data re-uploading.
        Returns
            sA (np.ndarray): Encoded statevector.

        """

        if theta.ndim == 1:
            theta_ur = theta.reshape(self.nx,self.nE,2)
        else:
            theta_ur = theta

        def U2(sub_thetas):
            # 2-parameter rotation operator
            Uo = Rz(sub_thetas[1])@Rx(sub_thetas[0])
            return Uo
        
        sA = [1.]


        def make_layer_theta(layer_params):
            gates = jax.vmap(U2)(layer_params)
            return reduce(jnp.kron, gates)
        
        layer_xin = reduce(jnp.kron,jax.vmap(Ry)(xt))

        def scan_body(carry_sA, layer_params):
            layer = jnp.dot(layer_xin, make_layer_theta(layer_params))
            new_sA= jnp.dot(layer,carry_sA)
            return new_sA, None
        
        sA = layer_xin[:,0]

        if self.nx >= 1:
            sA, _ = jax.lax.scan(scan_body, sA, theta_ur)
        
        return sA

    

    def array_to_encoderParameters(self, theta: jnp.ndarray) -> jnp.ndarray:
        """Convert a numpy FLAT array of parameters to the format required by the __call__ method.

        Args:
            theta (jax.numpy.ndarray): Numpy array of parameters.
        Returns:
            jax.numpy.ndarray: encoderParameters as numpy array with shape (nx,nE,2).
        """
        
        return theta.reshape(self.nx, self.nE, 2)



    def encoderParameters_to_array(self, theta: jnp.ndarray) -> jnp.ndarray:
        """Convert an object with the format required by the __call__ method to a numpy FLAT array.

        Args:
            theta (jax.numpy.ndarray): Numpy array of parameters with shape (nx,nE,2).
        Returns:
            jax.numpy.ndarray: flattened parameters array.
        """

        return theta.flatten()
    


    def getRndParameters(self, par_rng: Union[int, jax.Array] = 0) -> jnp.ndarray:
        """Generate random parameters for the ansatz.

        Args:
            rseed (Union[int, jax.numpy.random.Generator, None], optional): Random generator or seed for reproducibility. Defaults to None.
        Returns:
            jax.numpy.ndarray: Randomly generated parameters for the ansatz.
        """
        if not isinstance(par_rng,jax.Array): par_rng = jax.random.key(par_rng)
        par_rng, key = jax.random.split(par_rng)

        return jax.random.uniform(key,(self.nx, self.nE, 2))
    

    def tree_flatten(self):
        children = (self.NE,self.Nparams,self.info,)
        aux_data = (self.nE,self.nx,)
        return (children,aux_data)
    
    @classmethod
    def tree_unflatten(cls,aux_data,children):
        NE, Nparams, info = children
        obj = cls(*aux_data)
        obj.NE = NE
        obj.Nparams = Nparams
        obj.info = info
        return obj #cls(*aux_data)
    

    #deprecated:
    # def getShiftedParameters(self, theta_enc: np.ndarray, ish: int, shift: float) -> np.ndarray:
    #     """Get shifted parameters for the encoding unitary, when a single index is given and theta is in the emcParameter format.

    #     Args:
    #         theta (Union[list, np.ndarray]): Parameters to be shifted.
    #         ish (tuple): Indices of the parameters to be shifted.
    #         shift (float): Shift value.

    #     Returns:
    #         np.ndarray: Shifted parameters.
    #     """
    #     reupload_index = ish//(2*self.nE)
    #     qubit_index = (ish%(2*self.nE))//2
    #     group_index = ish % 2
    #     theta_sub = np.copy(theta_enc)
    #     theta_sub[reupload_index][qubit_index][group_index] += shift
    #     return theta_sub


    #deprecated:
    # def get_instructions_sequence(self, x_str:Union[np.ndarray,None]=None, theta_str:Union[np.ndarray,None]=None, x_color:Union[np.ndarray,None]=None, theta_color:Union[np.ndarray,None]=None):
    #     """ Get sequence of instructions for circuit drawing.
        
    #     Args:
    #         x_str
    #         theta_str (Union[np.ndarray,None]): Strings of parameters to fill in the circuit with format emcParameters of encodeP2. Defaults to None.
    #         x_color
    #         theta_color (Union[np.ndarray,None]): Strings of color to fill in the circuit boxes with format emcParameters of encodeP2. Defaults to None.

    #     Return:
    #         list: Flat sequence to draw the circuit.
    #     """

    #     sequence = []

    #     gates = [r'R_x',r'R_z']

    #     if x_str is None:
    #         x_str = np.full(self.nE, '()')
        
    #     if x_color is None:
    #         x_color = np.full(self.nE, "#65b97eff")

    #     if theta_str is None:
    #         theta_str = np.full((self.nx, self.nE, 2), '()')
        
    #     if theta_color is None:
    #         theta_color = np.full((self.nx, self.nE, 2), "#cfcfcfff")

    #     for il in range(len(theta_str)):
    #         subsequence = [{'gate': 'U', 'qubits': [i], 'label': r'R_y'+':'+x_str[i], 'fillcolor': x_color[i]} for i in range(self.nE)]
    #         sequence.append(subsequence)
    #         subsequence = [{'gate': 'U', 'qubits': [i], 'label': gates[j]+':'+theta_str[i,j], 'fillcolor': theta_color[i,j]} for i in range(self.nE) for j in [0,1]]
    #         sequence.append(subsequence)
    #     subsequence = [{'gate': 'U', 'qubits': [i], 'label': r'R_y'+':'+x_str[i], 'fillcolor': x_color[i]} for i in range(self.nE)]
    #     sequence.append(subsequence)
            

    #     return sequence



#deprecated:
# class encodeP3(encoderUnitary):

#     def __init__(self, nE:int, nx:int=0):
#         """Class constructor for the CZladder2p1 ansatz.

#         Args:
#             nE (int): Number of qubits in register E (Exchange).
#             nM (int): Number of qubits in register M (Memory).
#             nx (int): Data re-uploading order for each variable. Default is 0, meaning no re-uploading.
#         """
#         super().__init__(nE)
#         self.nx = nx
#         self.Nparams = 3*self.nE*self.nx
#         #self.info = {'name': 'encodeP3', 'nx': self.nx, 'Nparams': self.Nparams}
#         #self.__info__ = {'class': str(self.__class__), **self.__dict__}
#         #local_vars = locals()
#         ATTRS = {'nE': nE, 'nx': nx}
#         self.info |= {'class': self.__class__.__name__, 'attrs': ATTRS}

    
#     def __call__(self,xt:np.ndarray,theta:Union[np.ndarray, list]):
#         """Encoding ansatz V(xt), with data re-uploading. Each variable is encoded in a qubit, without entanglement.
#         Rotations are 3-parameters groups |Rx|-|Rz|-|Rx|.
#         This class must be inherited by or with emc.emulator class.

#         Args:
#             xt (numpy.array): x_(t) data. 2-rank tensor with shape (nT,nE)
#             theta (array): Trainable parameters (all). Order: parameters fill the groups in order, and then by columns acting on different qubits. Finally, layers of data re-uploading.

#         Returns
#             sA (numpy.array): Encoded statevector.

#         """

#         def U3(sub_thetas):
#             # 3-parameter rotation operator
#             Uo = Rx(sub_thetas[2])@Rz(sub_thetas[1])@Rx(sub_thetas[0])
#             return Uo
        
#         sA = [1.]
#         for j,xj in enumerate(xt):
#             encgat = Ry(xj) # encoding gate
#             Uin = np.copy(encgat)
#             for repi in range(self.nx):
#                 Uin = encgat@U3(theta[repi][j])@Uin
#             sAj = [Uin[0][0],Uin[1][0]] # initial state of qubit j - regA
#             sA = np.kron(sA,sAj)
        
#         return sA
    
    

#     def array_to_encoderParameters(self, theta: Union[list, np.ndarray]) -> np.ndarray:
#         """Convert a list or numpy array of parameters to the format required by the __call__ method.

#         Args:
#             theta (list or np.ndarray): Flat list or numpy array of parameters.

#         Returns:
#             np.ndarray: encoderParameters as numpy array with shape (nx,nE,3).
#         """
#         if isinstance(theta, list):
#             theta = np.array(theta)

#         return theta.reshape(self.nx, self.nE, 3)



#     def encoderParameters_to_array(self, theta: Union[list, np.ndarray]) -> np.ndarray:
#         """Convert an object with the format required by the __call__ method to a numpy array.

#         Args:
#             theta (list or np.ndarray): Flat list or numpy array of parameters.

#         Returns:
#             np.ndarray: flattened parameters array.
#         """

#         return theta.flatten()



#     def getRndParameters(self, par_rng: Union[int, np.random.Generator, None] = None) -> list:
#         """Generate random parameters for the ansatz.

#         Args:
#             rseed (Union[int, np.random.Generator, None], optional): Random generator or seed for reproducibility. Defaults to None.

#         Returns:
#             list: Randomly generated parameters for the ansatz.
#         """
#         if par_rng is not np.random.Generator: par_rng = np.random.default_rng(par_rng)

#         return par_rng.random((self.nx, self.nE, 3))
    


#     def getShiftedParameters(self, theta: np.ndarray, ish: int, shift: float) -> np.ndarray:
#         """Get shifted parameters for the encoding unitary, when a single index is given and theta is in the emcParameter format.

#         Args:
#             theta (Union[list, np.ndarray]): Parameters to be shifted.
#             ish (tuple): Indices of the parameters to be shifted.
#             shift (float): Shift value.

#         Returns:
#             np.ndarray: Shifted parameters.
#         """
#         reupload_index = ish//(3*self.nE)
#         qubit_index = (ish%(3*self.nE))//3
#         group_index = qubit_index % 3
#         theta_shifted = theta[reupload_index][qubit_index][group_index] + shift
#         return theta_shifted



#deprecated:
# class HaarRandom(evolverUnitary):
#     def __init__(self, nE:int, nM:int):
#         """Class constructor for the CZladder2p1 ansatz.

#         Args:
#             nE (int): Number of qubits in register E (Exchange).
#             nM (int): Number of qubits in register M (Memory).
#         """
        
#         super().__init__(nE, nM)

#         self.Nparams = 1
        
#         ATTRS = {'nE': nE, 'nM': nM}
#         self.info |= {'class': self.__class__.__name__, 'attrs': ATTRS}



#     def __call__(self, theta:Union[int, np.random.Generator, None]=None, tensor=True):
#         """Generate a Haar-random operator using the QR decomposition. https://pennylane.ai/qml/demos/tutorial_haar_measure
#         Args:
#             theta (Union[int, numpy.random.Generator, None]): Random number generator or seed. If None, it takes the instantiated one. Defaults to None.
#             tensor (bool): return tensor or matrix representation of evolver operator U. Defaults to True, meaning that the output shape is (nE,nM,nE,nM).
#         Return:
#             np.ndarray: 4-rank (or 2-tank) tensor evolver operator.
#         """

#         if theta==None or isinstance(theta,int): rng = np.random.default_rng(theta)
#         else: rng = theta

#         N = self.NE*self.NM
#         # Step 1
#         A, B = rng.normal(size=(N, N)), rng.normal(size=(N, N))
#         Z = A + 1j * B
#         # Step 2
#         Q, R = qr(Z)
#         # Step 3
#         Lambda = np.diag([R[i, i] / np.abs(R[i, i]) for i in range(N)])
#         # Step 4
#         Ut = np.dot(Q, Lambda)

#         if tensor:
#             return np.array([[Ut[self.NM*i:self.NM*(i+1),self.NM*j:self.NM*(j+1)] for i in range(self.NE)] for j in range(self.NE)]) # U divided!
#         else:
#             return Ut



#     def array_to_evolverParameters(self, theta:Union[list,np.ndarray]) -> np.random.Generator:
#         """Convert a list or numpy array of parameters to the format required by the __call__ method.
#            It returns a default random generator with the seed given by the only element in theta.

#         Args:
#             theta (list or np.ndarray): Flat list or numpy array of parameters.

#         Returns:
#             np.random.Generator: The only parameter is a random generator.
#         """
#         seed = theta[0]

#         return np.random.default_rng(seed)



#     def evolverParameters_to_array(self, theta:None) -> np.ndarray:
#         """Convert an object with the format required by the __call__ method to a numpy array.
#            Usual array conversion is not allowed in this class because the random number generator required by __call__ does not support non-data types.

#         Args:
#             theta (list or np.ndarray): Flat list or numpy array of parameters.

#         Returns:
#             tuple: A tuple containing two lists: inner parameters and outer parameters.
#         """

#         return np.array([np.NaN])
    


#     def getRndParameters(self, par_rng: Union[int, np.random.Generator, None] = None) -> np.random.Generator:
#         """Generate random parameters for the ansatz.

#         Args:
#             par_rng (Union[int, np.random.Generator, None], optional): Random seed for reproducibility. Defaults to None.

#         Returns:
#             np.random.Generator: The only parameter is a random generator.
#         """
#         if par_rng==None or isinstance(par_rng,int): par_rng = np.random.default_rng(par_rng)

#         return par_rng