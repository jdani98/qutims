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




def get_cnot_ladder_perm(n):
    """Generates the permutation indices for a CNOT ladder.
    A CNOT ladder transforms a basis state |x₁, x₂, x₃, ..., xₙ⟩ into
    |x₁, x₁ ⊕ x₂, x₁ ⊕ x₂ ⊕ x₃, ..., ⊕ⁿᵢ₌₁ xᵢ⟩, which contains the permutation of indices.
    For example, CNOT(1,2): |0,1,2,3⟩ ↦ |0,1,3,2⟩
                 CNOT(2,3) CNOT(1,2): |0,1,2,3,4,5,6,7⟩ ↦ |0,1,3,2,7,6,4,5⟩
    Since the ladder is multiplied by another operator, CNOT_ladder · U, the permutations act on the rows.
    Then, the transformation is U ↦ U[perm_indices,:] (this step is not done in this function).
    perm_indices tells us what row of the original operator must be placed at the current position.
    Example: in the second map, 4 ↦ 7. row 4 must be in row 7 now. Thus, perm_indices[7] = 4.
             in the second map, perm_indices = [0,1,3,2,6,7,5,4].
    """
    indices = jnp.arange(2**n, dtype=jnp.int32)
    
    # We need to extract bits from MSB to LSB
    # Bit positions: n-1, n-2, ..., 0
    bit_positions = jnp.arange(n - 1, -1, -1)
    
    def body_fun(carry_xor, pos):
        # Extract the bit at the current position
        current_bit = (indices >> pos) & 1
        # Compute the cumulative XOR (the ladder effect)
        new_xor = carry_xor ^ current_bit
        return new_xor, new_xor
    
    # carry_xor starts at 0, iterate through bit positions
    _, ladder_bits = jax.lax.scan(body_fun, jnp.zeros_like(indices), bit_positions)
    
    # Reconstruct the integer indices from the transformed bits
    # ladder_bits has shape (n, 2**n)
    powers_of_2 = 2**bit_positions
    # Sum(bits * 2^pos)
    permutation = jnp.sum(ladder_bits * powers_of_2[:, jnp.newaxis], axis=0)

    # The permutation list gives us the transformation of the corresponding index
    # However, we want the indices that we take from the original operator and place in the actual place
    # We have to transformation the function with argsort:
    perm_indices = jnp.argsort(permutation)  # This gets the indices that would sort the permutation array
    return perm_indices




def get_cnot_etom_perm(nA,nB):
    """Generates the permutation indices for the "E to M" CNOT layer.
    This layer acts as a multicontrolled-X⊗ⁿᴮ, where the multicontrol is the same as the parity of first nA bits.
    Then, for each index, this function first takes the parity of first nA bits, and then it applies X⊗ⁿᴮ over the
    remaining bits if the parity is one and does nothing if it is zero.
    """
    n = nA + nB
    indices = jnp.arange(2**n, dtype=jnp.int32)

    mask = (1<<nB) - 1
    
    def reduced_parity(x):
        y = x >> (n-nA)
        # this works for 32-bit integers
        y ^= y >> 16
        y ^= y >> 8
        y ^= y >> 4
        y ^= y >> 2
        y ^= y >> 1
        # The result is in the last bit (LSB)
        return y & 1
    
    def apply_multictrlmultixor(x):
        control_match = reduced_parity(x)
        return x ^ (control_match*mask)

    # We do not need the inverse transformation as in get_cnot_ladder_perm, because the transformation is symmetricl, so we can directly return the transformed indices.
    
    return jax.vmap(apply_multictrlmultixor)(indices)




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
    


    def getRndParameters(self, par_key:jax.Array) -> jnp.ndarray:
        """Generate random parameters for the ansatz.

        Args:
            par_key (jax.Array): Random key for reproducibility.

        Returns:
            jax.numpy.ndarray, jax.Array: Randomly generated parameters for the ansatz, Random key
        """

        par_key, subkey = jax.random.split(par_key)
        theta_inner = jax.random.uniform(subkey, (self.nL, self.nE + self.nM, 2))
        par_key, subkey = jax.random.split(par_key)
        theta_outl = jax.random.uniform(subkey, self.nE)

        theta_ur = jnp.zeros((self.nL+1,self.nE+self.nM,2))
        theta_ur = theta_ur.at[:self.nL,:,:].set(theta_inner)
        theta_ur = theta_ur.at[self.nL,:self.nE,0].set(theta_outl)

        return theta_ur, par_key
    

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




@register_pytree_node_class
class CZme3(evolverUnitary):

    def __init__(self, nE:int, nM:int, nL:int=1):
        """Class constructor for the CZme3 ansatz.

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

        self.Nparams = 3*((self.nE+self.nM)*self.nL + self.nE)
        #self.info = {'name': 'CZladder2p1', 'nL': self.nL, 'Nparams': self.Nparams}

        # Prepare multi-entanglement diagonal operator
        sign0 = jnp.array([+1,-1], dtype=int)
        signB = reduce(jnp.kron, [sign0]*self.nM)
        signA = reduce(jnp.kron, [sign0]*self.nE)
        idenB = jnp.ones(self.NM, dtype=int)
        signsB = jnp.vstack((idenB,signB))
        boolsA = jnp.array((1-signA)/2, dtype=int)
        csign = jnp.concatenate([signsB[it] for it in boolsA])
        
        self.csign = jnp.array(csign, dtype=jnp.complex64)
        
        #ATTRS = {'nE': nE, 'nM': nM, 'nL': nL}
        
        self.info |= {'_class_': self.__class__.__name__, '_args_': ARGS}
    


    def __call__(self,theta:jnp.ndarray,tensor:bool=True):
        """Multilayer high-entanglement (Multi-Entangled) ansatz. Rotation gates are 3-parameters groups |Rx|-|Rz|-|Rx|.
           A layer consists of rotations and controlled-Z (CZ) gates, entangling every qubit in reg. E with every qubit in reg. M.
           A final layer of rotations is applied on reg. E qubits before measurement.

        Args:
            theta (jax.numpy.ndarray): trainable parameters. Order: parameters fill the groups |Rx|-|Rz|-|Rx| in order. Then, the qubits from above.
                                       Finally, they fill the layers in order.
                                       Accepts both flattened and unravelled form. If flattened, length must be 3*(nL*(nE+nM)+nE), else, shape must be (nL+1,nE+nM,3) and 
                                       elements [nL,nE:,:] are not involved in gradient computation.
            tensor (bool): return tensor or matrix representation of evolver operator U. Defaults to True, meaning that the output shape is (nE,nM,nE,nM).

        Returns:
            jax.numpy.ndarray: 4-rank (or 2-rank) tensor operator for evolution of the quantum state.
        """

        theta_ur = jnp.zeros((self.nL+1,self.nE+self.nM,3)) # theta_unravelled

        if theta.ndim == 1:
            theta_ur = theta_ur.at[:self.nL,:,:].set(theta[:-3*self.nE].reshape((self.nL,self.nE+self.nM,3)))
            theta_ur = theta_ur.at[self.nL,:self.nE,:].set(theta[-3*self.nE:].reshape((self.nE,3)))
        #theta_inner, theta_outl = theta
        else:
            theta_ur = theta

        def U3(sub_thetas):
            # 2-parameter rotation operator
            Uo = Rx(sub_thetas[2])@Rz(sub_thetas[1])@Rx(sub_thetas[0])
            return Uo

        def make_layer_op(layer_params):
            #@Gemini Parallelize U2 creation over all qubits at once
            gates = jax.vmap(U3)(layer_params)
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
        gatese = jax.vmap(U3)(theta_ur[self.nL,:self.nE,:])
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

        theta_ur = jnp.zeros((self.nL+1,self.nE+self.nM,3))
        theta_ur = theta_ur.at[:self.nL,:,:].set(theta[:-3*self.nE].reshape(self.nL,self.nE+self.nM,3))

        theta_ur = theta_ur.at[self.nL,:self.nE,:].set(theta[-3*self.nE:].reshape((self.nE,3)))

        return theta_ur



    def evolverParameters_to_array(self, theta: jnp.ndarray) -> jnp.ndarray:
        """Convert an object with the format required by the __call__ method to a numpy flat array.

        Args:
            theta (list or np.ndarray): Flat list or numpy array of parameters.

        Returns:
            tuple: A tuple containing two lists: inner parameters and outer parameters.
        """

        return jnp.concatenate([theta[:self.nL,:,:].flatten(),theta[self.nL,:self.nE,:].flatten()])
    


    def getRndParameters(self, par_key:jax.Array) -> jnp.ndarray:
        """Generate random parameters for the ansatz.

        Args:
            par_key (jax.Array): Random key for reproducibility.

        Returns:
            jax.numpy.ndarray, jax.Array: Randomly generated parameters for the ansatz, Random key
        """

        par_key, subkey = jax.random.split(par_key)
        theta_inner = jax.random.uniform(subkey, (self.nL, self.nE + self.nM, 3))
        par_key, subkey = jax.random.split(par_key)
        theta_outl = jax.random.uniform(subkey, (self.nE,3))

        theta_ur = jnp.zeros((self.nL+1,self.nE+self.nM,3))
        theta_ur = theta_ur.at[:self.nL,:,:].set(theta_inner)
        theta_ur = theta_ur.at[self.nL,:self.nE,:].set(theta_outl)

        return theta_ur, par_key
    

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




@register_pytree_node_class
class RealAmplitudes(evolverUnitary):

    def __init__(self, nE:int, nM:int, nL:int, entanglement:str='linear'):
        """Class constructor for the RealAmplitudes ansatz. Origin: qiskit.circuit.library.RealAmplitudes (deprecated in v2.0 - see real_amplitudes).
        
        Args:
            nE (int): Number of qubits in register E (Exchange).
            nM (int): Number of qubits in register M (Memory).
            nL (int): Number of rotation+entanglement layers in ansatz. The actual number is nL+1, the last one acting only on register E.
            entanglement (str): (NEW in this version) Specifies the entanglement structure. Can be: 
                                * 'full' -> Not Available.
                                * 'etom' -> (E to M) entangles all qubits in E with all in M, but no intra-register entanglement
                                * 'linear' -> ladder from top to bottom
                                * 'reverse_linear' -> Not Available.
                                * 'circular' -> Not Available.
                                * 'sca' -> Not Available.
        """

        super().__init__(nE, nM)

        ARGS = dict(locals())
        ARGS.pop('self', None)
        ARGS.pop('__class__', None)

        self.nL = nL
        self.entanglement = entanglement

        self.Nparams = (self.nE+self.nM)*self.nL + self.nE
        #self.info = {'name': 'CZladder2p1', 'nL': self.nL, 'Nparams': self.Nparams}

        if self.entanglement == 'full':
            raise ValueError('full entanglement is not available in the current version.')
        elif self.entanglement == 'etom':
            self.cperm = get_cnot_etom_perm(self.nE,self.nM)
        elif self.entanglement == 'linear':
            self.cperm = get_cnot_ladder_perm(self.nE+self.nM)
        elif self.entanglement == 'reverse_linear':
            raise ValueError('reverse_linear is not available in the current version.')
        elif self.entanglement == 'circular':
            raise ValueError('circular entanglement is not available in the current version.')
        elif self.entanglement == 'sca':
            raise ValueError('sca entanglement is not available in the current version.')
        else:
            raise ValueError('Invalid entanglement structure specified. Must be one of: full, etom, linear, reverse_linear, circular, sca.')
        
        #ATTRS = {'nE': nE, 'nM': nM, 'nL': nL}
        
        self.info |= {'_class_': self.__class__.__name__, '_args_': ARGS}



    def __call__(self,theta:jnp.ndarray,tensor:bool=True):
        """RealAmplitudes ansatz. Rotation gates are Ry, which do not have complex components.
           A layer consists of rotations and controlled-NOT (CNOT) gates, entangling every qubit in reg. E with every qubit in reg. M with the structure
           specified by the 'entanglement' argument in the class' constructor.
           A final layer of rotations is applied on reg. E qubits before measurement.

        Args:
            theta (jax.numpy.ndarray): trainable parameters. Order: parameters fill the qubits from above. Then, they fill the layers in order.
                                       Accepts both flattened and unravelled form. If flattened, length must be nL*(nE+nM)+nE, else, shape must be (nL+1,nE+nM) and 
                                       elements [nL,nE:] are not involved in gradient computation.
            tensor (bool): return tensor or matrix representation of evolver operator U. Defaults to True, meaning that the output shape is (nE,nM,nE,nM).

        Returns:
            jax.numpy.ndarray: 4-rank (or 2-rank) tensor operator for evolution of the quantum state.
        """

        theta_ur = jnp.zeros((self.nL+1,self.nE+self.nM)) # theta_unravelled

        if theta.ndim == 1:
            theta_ur = theta_ur.at[:self.nL,:].set(theta[:-self.nE].reshape((self.nL,self.nE+self.nM)))
            theta_ur = theta_ur.at[self.nL,:self.nE].set(theta[-self.nE:])
        #theta_inner, theta_outl = theta
        else:
            theta_ur = theta

        def make_layer_op(layer_params):
            #@Gemini Parallelize U2 creation over all qubits at once
            gates = jax.vmap(Ry)(layer_params)
            # Combine all 2x2 gates into the full operator via Kronecker product
            # reduce is efficient here because we assume n is small (<20)
            return reduce(jnp.kron, gates)
        
        # Process LAYER 0 (initial)
        Uem = make_layer_op(theta_ur[0])
        Ut = Uem[self.cperm,:] # the action of CNOTs are permutations of row indices

        # Process LAYERS from 1 to nL
        # We use lax.scan for efficiency, carrying 'Ut' through the layers
        def scan_body(carry_Ut, layer_params):
            U_layer = make_layer_op(layer_params)
            U_entangled = U_layer[self.cperm,:]
            new_Ut = jnp.dot(U_entangled, carry_Ut)
            return new_Ut, None
        
        if self.nL > 1:
            # Iterate over theta_ur from index 1 to -1
            Ut, _ = jax.lax.scan(scan_body, Ut, theta_ur[1:-1])
        
        # Rotations pre-measurement
        gatese = jax.vmap(Ry)(theta_ur[self.nL,:self.nE])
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

        theta_ur = jnp.zeros((self.nL+1,self.nE+self.nM))
        theta_ur = theta_ur.at[:self.nL,:].set(theta[:-self.nE].reshape(self.nL,self.nE+self.nM))

        theta_ur = theta_ur.at[self.nL,:self.nE].set(theta[-self.nE:])

        return theta_ur



    def evolverParameters_to_array(self, theta: jnp.ndarray) -> jnp.ndarray:
        """Convert an object with the format required by the __call__ method to a numpy flat array.

        Args:
            theta (list or np.ndarray): Flat list or numpy array of parameters.

        Returns:
            tuple: A tuple containing two lists: inner parameters and outer parameters.
        """

        return jnp.concatenate([theta[:self.nL,:].flatten(),theta[self.nL,:self.nE].flatten()])
    


    def getRndParameters(self, par_key:jax.Array) -> jnp.ndarray:
        """Generate random parameters for the ansatz.

        Args:
            par_key (jax.Array): Random key for reproducibility.

        Returns:
            jax.numpy.ndarray, jax.Array: Randomly generated parameters for the ansatz, Random key
        """

        par_key, subkey = jax.random.split(par_key)
        theta_inner = jax.random.uniform(subkey, (self.nL, self.nE + self.nM))
        par_key, subkey = jax.random.split(par_key)
        theta_outl = jax.random.uniform(subkey, (self.nE))

        theta_ur = jnp.zeros((self.nL+1,self.nE+self.nM))
        theta_ur = theta_ur.at[:self.nL,:].set(theta_inner)
        theta_ur = theta_ur.at[self.nL,:self.nE].set(theta_outl)

        return theta_ur, par_key
    

    def tree_flatten(self):
        children = (self.NE,self.NM,self.Nparams,self.cperm,self.info,)
        aux_data = (self.nE,self.nM,self.nL,self.entanglement)
        return (children,aux_data)
    
    @classmethod
    def tree_unflatten(cls,aux_data,children):
        NE,NM,Nparams,cperm,info = children
        obj = cls(*aux_data)
        obj.NE=NE
        obj.NM=NM
        obj.Nparams=Nparams
        obj.cperm=cperm
        obj.info=info
        return obj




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
    


    def getRndParameters(self, par_key:jax.Array) -> jnp.ndarray:
        """Generate random parameters for the ansatz.

        Args:
            rseed (Union[int, jax.numpy.random.Generator, None], optional): Random generator or seed for reproducibility. Defaults to None.
        Returns:
            jax.numpy.ndarray, jax.Array: Randomly generated parameters for the ansatz, Random key.
        """

        par_key, subkey = jax.random.split(par_key)

        return jax.random.uniform(subkey,(self.nx, self.nE, 2)), par_key
    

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




@register_pytree_node_class
class encodeP3(encoderUnitary):

    def __init__(self, nE:int, nx:int=0):
        """Class constructor for the CZladder2p1 ansatz.

        Args:
            nE (int): Number of qubits in register E (Exchange).
            nx (int): Data re-uploading order for each variable. Default is 0, meaning no re-uploading.
        """
        super().__init__(nE)
        self.nx = nx
        self.Nparams = 3*self.nE*self.nx
        ARGS = dict(locals())
        ARGS.pop('self', None)
        ARGS.pop('__class__', None)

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
            theta_ur = theta.reshape(self.nx,self.nE,3)
        else:
            theta_ur = theta

        def U3(sub_thetas):
            # 2-parameter rotation operator
            Uo = Rx(sub_thetas[2])@Rz(sub_thetas[1])@Rx(sub_thetas[0])
            return Uo
        
        sA = [1.]


        def make_layer_theta(layer_params):
            gates = jax.vmap(U3)(layer_params)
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
        
        return theta.reshape(self.nx, self.nE, 3)



    def encoderParameters_to_array(self, theta: jnp.ndarray) -> jnp.ndarray:
        """Convert an object with the format required by the __call__ method to a numpy FLAT array.

        Args:
            theta (jax.numpy.ndarray): Numpy array of parameters with shape (nx,nE,2).
        Returns:
            jax.numpy.ndarray: flattened parameters array.
        """

        return theta.flatten()
    


    def getRndParameters(self, par_key:jax.Array) -> jnp.ndarray:
        """Generate random parameters for the ansatz.

        Args:
            rseed (Union[int, jax.numpy.random.Generator, None], optional): Random generator or seed for reproducibility. Defaults to None.
        Returns:
            jax.numpy.ndarray, jax.Array: Randomly generated parameters for the ansatz, Random key.
        """

        par_key, subkey = jax.random.split(par_key)

        return jax.random.uniform(subkey,(self.nx, self.nE, 3)), par_key
    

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
        return obj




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