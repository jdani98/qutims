# -*- coding: utf-8 -*-

"""
 Title: Exchange-Memory Controlled QRNN emulation.
 Description: This module contains the class emulator, which contains the methods for density matrix emulation of the QRNN model.

Created (current version) 23/01/2026
@author: jdviqueira

Copyright 2026 José Daniel Viqueira
"""

import jax
import jax.numpy as jnp
from jax.tree_util import register_pytree_node_class
from functools import partial

from qurecnets.unilayers import encoderUnitary, evolverUnitary
from qurecnets.outlayers import outOperator
from qurecnets.phys import magnitude

from typing import Union


@register_pytree_node_class
class emcParameters:
    """Class for storing the trainable parameters of the emulator.
    Contains the parameters for encoding, evolution and output layer.
    """

    def __init__(self, encoder:jnp.ndarray, evolver:jnp.ndarray, outlayer:jnp.ndarray, par_seed:int=0):
        """Class constructor
        """
        # self.rng = np.random.default_rng(par_rng)

        self.evolver = evolver
        self.encoder = encoder
        self.outlayer = outlayer
        self.par_seed = par_seed
    
        # self.evolverParameters = evolver.getRndParameters(self.rng)
        # self.encoderParameters = encoder.getRndParameters(self.rng)
        # self.outParameters = outlayer.getRndParameters(self.rng)
    

    
    def __str__(self):
        # We will build a list of strings and then join them
        output_lines = []
        
        output_lines.append(f"  - {'encodeParameters'}:")
        value_string = str(self.encoder).replace('\n', '\n    ')
        output_lines.append(f"    {value_string}")

        output_lines.append(f"  - {'evolveParameters'}:")
        value_string = str(self.evolver).replace('\n', '\n    ')
        output_lines.append(f"    {value_string}")

        output_lines.append(f"  - {'outParameters'}:")
        value_string = str(self.outlayer).replace('\n', '\n    ')
        output_lines.append(f"    {value_string}")
        
        # Join all the lines with a newline character
        return "\n".join(output_lines)



    def tree_flatten(self):
        children = (self.encoder,self.evolver,self.outlayer,self.par_seed,)
        return (children, None)
    
    @classmethod
    def tree_unflatten(cls,aux_data,children):
        return cls(*children)



class QuantumRecurrentNet:
    def __init__(self):
        self.info = {}



@register_pytree_node_class
class EMCNet(QuantumRecurrentNet):
    """Class for emulation of Exchange-Memory-Control Quantum Recurrent Neural Network using operator-sum representation.
    Contains methods for evaluation and gradients. Evaluation must receive input data and trainable parameters and 
    return a nT-length array with a linear combination of a set of observables' expectation values each time step.
    """

    def __init__(self, nT:int, nE:int, nM:int, encoder:encoderUnitary, evolver:evolverUnitary, outlayer:outOperator, shots:Union[int,None]=0, shot_seed:int=0, par_seed:int=0):
        """Class constructor to define emulator's attributes. The QRNN inner structure is defined through encoderUnitary, evolverUnitary and outOperator objects.

        Args:
            nT (int): Number of time steps of the time series.
            nE (int): Number of qubits in register E (Exchange).
            nM (int): Number of qubits in register M (Memory).
            encoder (encoderUnitary): Unitary operator for data encoding.
            evolver (evolverUnitary): Unitary operator for state evolution.
            outlayer (outOperator): Operator for outputlayer.
            shots (int, optional): Fixed number of shots for sampling noise. If 0, no sampling noise. Defaults to 0.
                                   Sampling noise is stochastic gaussian noise added to the expectation value, with a standard deviation given by quantum mechanics postulates.
            shot_seed (int, optional): Fixed seed for sampling noise. Defaults to 0.
            par_seed (int, optional): Fixed seed for random parameter initialization. Defaults to 0.
        """

        ARGS = dict(locals())
        ARGS.pop('self', None)

        assert nE > 0, "Number of qubits in E cannot be 0."
        assert nE == encoder.nE and nE == evolver.nE and nE == outlayer.nE, "Number of qubits in E must be the same for encoder, evolver and outlayer."
        assert nM == evolver.nM, "Number of qubits in M must be the same for evolver."

        self.nT = nT
        self.nE = nE
        self.nM = nM
        
        self.NE = 2**nE
        self.NM = 2**nM

        self.encoder = encoder
        self.evolver = evolver
        self.outlayer = outlayer

        self.shots = shots
        self.shot_seed = shot_seed
        self.shot_key = jax.random.PRNGKey(shot_seed)

        self.par_seed = par_seed
        self.par_key  = jax.random.PRNGKey(par_seed)

        self.Nparams = self.encoder.Nparams + self.evolver.Nparams + self.outlayer.Nparams

        self.ncev_analytic = (self.encoder.Nparams + self.evolver.Nparams) * self.nT

        #local_vars = locals()
        #ATTRS = {'nT': nT, 'nE': nE, 'nM': nM, 'shots': shots, 'shot_seed': shot_seed, 'par_seed': par_seed}
        INFO = {'_class_': self.__class__.__name__, '_args_': ARGS}
        INFO['_args_']['encoder'] = self.encoder.info
        INFO['_args_']['evolver'] = self.evolver.info
        INFO['_args_']['outlayer'] = self.outlayer.info
        self.info = INFO

    


    def array_to_emcParameters(self, params:jnp.ndarray) -> emcParameters:
        """Convert an array of parameters to an emcParameters object.
           The parameters fill emcParameters in the following order: [encoderParams, evolverParams, outlayerParams].

        Args:
            params (jax.numpy.ndarray): Array of parameters for encoding and evolution unitaries, and output layer.

        Returns:
            emcParameters: An object containing the parameters for encoding, evolution and output layer.
        """
        assert len(params) >= self.Nparams, 'len(params) cannot be lower than the number of parameters required by the model.'
        if len(params) > self.Nparams: '[WARNING] len(params) is higher than the number of parameters required by the model. Remaining components will be ignored.'

        if type(params) is not jnp.ndarray:
            params = jnp.array(params)
        
        parameters = emcParameters(self.encoder.array_to_encoderParameters(params[:self.encoder.Nparams]),
                                   self.evolver.array_to_evolverParameters(params[self.encoder.Nparams:self.encoder.Nparams+self.evolver.Nparams]),
                                   self.outlayer.array_to_outParameters(params[self.encoder.Nparams+self.evolver.Nparams:]))

        return parameters
    


    def emcParameters_to_array(self, parameters:emcParameters) -> jnp.ndarray:
        """Convert an emcParameters object to a flat array of parameters.
           The parameters fill the array in the following order: [encoderParams, evolverParams, outlayerParams].
           The inner order depends on the imported classes encoderUnitary, evolverUnitary and outOperator.

        Args:
            parameters (emcParameters): An object containing the parameters for encoding, evolution and output layer.

        Returns:
            jax.numpy.ndarray: An array of parameters for encoding and evolution unitaries.
        """
        return jnp.concatenate((self.encoder.encoderParameters_to_array(parameters.encoder),
                               self.evolver.evolverParameters_to_array(parameters.evolver),
                               self.outlayer.outParameters_to_array(parameters.outlayer)))
    


    def getRndParameters(self, par_seed:Union[int,None]=None) -> emcParameters:
        """Get random parameters for encoding, evolution and output layer.

        Args:
            par_seed (int, optional): Seed for random number generator. Defaults to 0.

        Returns:
            emcParameters: An object containing the random parameters for encoding, evolution and output layer.
        """

        if par_seed==None: par_key = self.par_key
        if isinstance(par_seed,int): par_key = jax.random.PRNGKey(par_seed)

        parameters = emcParameters(self.encoder, self.evolver, self.outlayer)
        parameters.encoder, next_key = self.encoder.getRndParameters(par_key)
        parameters.evolver, next_key = self.evolver.getRndParameters(next_key)
        parameters.outlayer, next_key = self.outlayer.getRndParameters(next_key)

        if par_seed==None: self.par_key = next_key

        return parameters


    #@partial(jax.jit, static_argnums=(0,))
    def __call__(self, theta:Union[emcParameters, jnp.ndarray], x:jnp.ndarray, shots:Union[int,None]=None, shot_seed:Union[int,None]=None):
        """Emulation of QRNN. It takes multidimensional data for each time step and this method returns the expectation values every
        time step after Density Matrix emulation. This method uses an Operator-Sum Representation for reducing memory and time requirements.

        Args:
            theta (Union[emcParameters, jax.numpy.ndarray, list]): Trainable parameters for encoding and evolution unitaries. Order: see 'encode' and 'evolve' methods.
            x (Union[jax.numpy.ndarray, list]): Input data. Its shape must be (nT,nE)
            shots (Union[int,None], optional): Number of shots for simulated sampling noise. Defaults to None.
                                               If None, the number is defined in the constructor; else, the argument value is considered.
            shot_seed (Union[int,None], optional): random generator or seed for sampling noise. Defaults to None.
                                                   If None, the number is defined in the constructor; else, the argument value is considered.

        Returns:
            jax.numpy.array: An array of expectation values for every time step.
        """

        assert x.shape==(self.nT,self.nE), "Input shape mismatch"

        if type(theta) is not emcParameters:
            theta = self.array_to_emcParameters(theta)

        Ut = self.evolver(theta.evolver)

        rhoM_init = jnp.zeros((self.NM, self.NM), dtype=jnp.complex64)
        rhoM_init = rhoM_init.at[0, 0].set(1.0 + 0j)

        def scan_fn(rhoB_prev, xi):
            sA = self.encoder(xi, theta.encoder)
            Eks = jnp.einsum('i,ijkl->jkl', sA, Ut)
            def apply_kraus(Ek):
                return Ek @ rhoB_prev @ Ek.conj().T
            kraus_results = jax.vmap(apply_kraus)(Eks)
            probs_ib = jax.vmap(jnp.trace)(kraus_results).real
            rhoB_new = jnp.sum(kraus_results, axis=0)
            return rhoB_new, probs_ib

        _, probs = jax.lax.scan(scan_fn, rhoM_init, x)


        if shots==None: shots = self.shots
        if shot_seed==None: shot_key = self.shot_key
        if isinstance(shot_seed,int): shot_key = jax.random.key(shot_seed)

        output, final_key = self.outlayer(theta.outlayer, probs, shots=shots, shot_key=shot_key)

        if shot_seed==None: self.shot_key = final_key

        return output
    


    def tree_flatten(self):
        children = (self.NE,self.NM,self.Nparams,self.ncev_analytic,self.info,self.shot_key,self.par_key,)
        aux_data = (self.nT,self.nE,self.nM,self.encoder,self.evolver,self.outlayer,self.shots,self.shot_seed,self.par_seed,)
        return (children, aux_data)
    
    @classmethod
    def tree_unflatten(cls,aux_data,children):
        NE,NM,Nparams,ncev_analytic,info,shot_key,par_key = children
        obj=cls(*aux_data)
        obj.NE=NE
        obj.NM=NM
        obj.Nparams=Nparams
        obj.ncev_analytic=ncev_analytic
        obj.info=info
        obj.shot_key=shot_key
        obj.par_key=par_key
        return obj


    #deprecated:
    # def psr1_encode(self, theta:Union[emcParameters, np.ndarray, list],x:Union[np.ndarray, list], ish:int,  shots:Union[int,None]=None, shot_rng:Union[int,np.random.Generator,None]=None):
    #     """Compute the partial derivative with respect to the parameter theta_ish using the Parameter Shift Rule.

    #     Args:
    #         theta (Union[emcParameters, numpy.ndarray, list]): Trainable parameters for encoding and evolution unitaries. Order: see 'encode' and 'evolve' methods.
    #         x (Union[numpy.ndarray, list]): Input data. Its shape must be (nT,nE).
    #         ish (int): Shifted parameters + and -.
    #         shots (Union[int,None], optional): Number of shots for simulated sampling noise. Defaults to None.
    #                                            If None, the number is defined in the constructor; else, the argument value is considered.
    #         shot_rng (Union[int,np.random.Generator,None]=None, optional): random generator or seed for sampling noise. Defaults to None.
    #                                                                        If None, the number is defined in the constructor; else, the argument value is considered.

    #     Returns:
    #         numpy.array: nT-length array with the partial derivative of the observable every time step.
    #     """

    #     if type(theta) is not emcParameters:
    #         theta = self.array_to_emcParameters(theta)
        
    #     theta_enc = theta.encode
    #     theta_ps = self.encoder.getShiftedParameters(theta_enc, ish, np.pi/2.)
    #     theta_ms = self.encoder.getShiftedParameters(theta_enc, ish, -np.pi/2.)

    #     Ut = self.evolver(theta.evolve)

    #     if shots==None: shots = self.shots
    #     if shot_rng==None: shot_rng = self.shot_rng
    #     if type(shot_rng) is int: shot_rng = np.random.default_rng(shot_rng)

    #     def evaluate_sh(theta,thetash,tsh,shots,shot_rng):
    #         probs = []
    #         rhoB = np.zeros([self.NM,self.NM]); rhoB[0,0] = 1.

    #         for ib in range(self.nT):
    #             if ib!=tsh:
    #                 sA = self.encoder(x[ib], theta.encode)
    #             else:
    #                 sA = self.encoder(x[ib], thetash)

    #             rhoB_tm1 = np.copy(rhoB)
                
    #             ### create Eks
    #             Eks = np.zeros([self.NE,self.NM,self.NM], dtype=np.complex128)
    #             for sAi,Ui in zip(sA,Ut):
    #                 Eks += sAi*Ui
    #             EksD = np.array([np.conjugate(Eki.T) for Eki in Eks])
    #             ###
    #             rhoB = np.zeros([self.NM,self.NM], dtype=np.complex128)
    #             probs_ib = []
    #             for Ek,EkD in zip(Eks,EksD):
    #                 Ek_rhoB_EkD = Ek@rhoB_tm1@EkD
    #                 probs_ib.append(np.trace(Ek_rhoB_EkD).real)
    #                 rhoB += Ek_rhoB_EkD
                
    #             probs.append(probs_ib)
            
    #         return self.outlayer(theta.out, np.array(probs), shots=shots, shot_rng=shot_rng)


    #     deriv =  np.sum(np.array([evaluate_sh(theta,theta_ps,t,shots,shot_rng) for t in range(self.nT)]), axis=0)
    #     deriv -= np.sum(np.array([evaluate_sh(theta,theta_ms,t,shots,shot_rng) for t in range(self.nT)]), axis=0)
    #     return list(deriv/2.)
        

    #deprecated:
    # def psr1_evolve(self, theta:Union[emcParameters, np.ndarray, list],x:Union[np.ndarray, list], ish:int,  shots:Union[int,None]=None, shot_rng:Union[int,np.random.Generator,None]=None):
    #     """Compute the partial derivative with respect to the parameter theta_ish using the Parameter Shift Rule.

    #     Args:
    #         theta (Union[emcParameters, numpy.ndarray, list]): Trainable parameters for encoding and evolution unitaries. Order: see 'encode' and 'evolve' methods.
    #         x (Union[numpy.ndarray, list]): Input data. Its shape must be (nT,nE).
    #         ish (int): Shifted parameters + and -.
    #         shots (Union[int,None], optional): Number of shots for simulated sampling noise. Defaults to None.
    #                                            If None, the number is defined in the constructor; else, the argument value is considered.
    #         shot_rng (Union[int,np.random.Generator,None], optional): random generator or seed for sampling noise. Defaults to None.
    #                                                                   If None, the number is defined in the constructor; else, the argument value is considered.

    #     Returns:
    #         numpy.array: nT-length array with the partial derivative of the observable every time step.
    #     """

    #     if type(theta) is not emcParameters:
    #         theta = self.array_to_emcParameters(theta)
        

    #     theta_evo = theta.evolve
    #     theta_ps = self.evolver.getShiftedParameters(theta_evo, ish, np.pi/2.)
    #     theta_ms = self.evolver.getShiftedParameters(theta_evo, ish, -np.pi/2.)

    #     Ut =  self.evolver(theta.evolve)
    #     UtP = self.evolver(theta_ps)
    #     UtM = self.evolver(theta_ms)

    #     if shots==None: shots = self.shots
    #     if shot_rng==None: shot_rng = self.shot_rng
    #     if type(shot_rng) is int: shot_rng = np.random.default_rng(shot_rng)

    #     def evaluate_sh(U,Ush,tsh,shots,shot_rng):
    #         probs = []
    #         rhoB = np.zeros([self.NM,self.NM]); rhoB[0,0] = 1.

    #         for ib in range(self.nT):
    #             sA = self.encoder(x[ib], theta.encode)
    #             if ib!=tsh:
    #                 A = Ut 
    #             else:
    #                 A = Ush

    #             rhoB_tm1 = np.copy(rhoB)
                
    #             ### create Eks
    #             Eks = np.zeros([self.NE,self.NM,self.NM], dtype=np.complex128)
    #             for sAi,Ui in zip(sA,A):
    #                 Eks += sAi*Ui
    #             EksD = np.array([np.conjugate(Eki.T) for Eki in Eks])
    #             ###
                
    #             rhoB = np.zeros([self.NM,self.NM], dtype=np.complex128)
    #             probs_ib = []
    #             for Ek,EkD in zip(Eks,EksD):
    #                 Ek_rhoB_EkD = Ek@rhoB_tm1@EkD
    #                 probs_ib.append(np.trace(Ek_rhoB_EkD).real)
    #                 rhoB += Ek_rhoB_EkD
                
    #             probs.append(probs_ib)
            
    #         return self.outlayer(theta.out, np.array(probs), shots=shots, shot_rng=shot_rng)


    #     deriv =  np.sum(np.array([evaluate_sh(Ut,UtP,t,shots,shot_rng) for t in range(self.nT)]), axis=0)
    #     deriv -= np.sum(np.array([evaluate_sh(Ut,UtM,t,shots,shot_rng) for t in range(self.nT)]), axis=0)
    #     return list(deriv/2.)
    

    #deprecated:
    # def psr1_out(self, theta:Union[emcParameters, np.ndarray, list],x:Union[np.ndarray, list], ish:int,  shots:Union[int,None]=None, shot_rng:Union[int,np.random.Generator,None]=None):
    #     """Compute the partial derivative with respect to the parameter theta_ish using the Parameter Shift Rule.

    #     Args:
    #         theta (Union[emcParameters, numpy.ndarray, list]): Trainable parameters for encoding and evolution unitaries. Order: see 'encode' and 'evolve' methods.
    #         x (Union[numpy.ndarray, list]): Input data. Its shape must be (nT,nE).
    #         ish (int): Shifted parameters + and -.
    #         shots (Union[int,None], optional): Number of shots for simulated sampling noise. Defaults to None.
    #                                            If None, the number is defined in the constructor; else, the argument value is considered.
    #         shot_rng (Union[int,np.random.Generator,None], optional): random generator or seed for sampling noise. Defaults to None.
    #                                                                   If None, the number is defined in the constructor; else, the argument value is considered.

    #     Returns:
    #         numpy.array: nT-length array with the partial derivative of the observable every time step.
    #     """

    #     if type(theta) is not emcParameters:
    #         theta = self.array_to_emcParameters(theta)
        
    #     Ut =  self.evolver(theta.evolve)
 
    #     probs = []
    #     rhoB = np.zeros([self.NM,self.NM]); rhoB[0,0] = 1.

    #     for ib in range(self.nT):
    #         sA = self.encoder(x[ib], theta.encode)

    #         rhoB_tm1 = np.copy(rhoB)
            
    #         ### create Eks
    #         Eks = np.zeros([self.NE,self.NM,self.NM], dtype=np.complex128)
    #         for sAi,Ui in zip(sA,Ut):
    #             Eks += sAi*Ui
    #         EksD = np.array([np.conjugate(Eki.T) for Eki in Eks])
    #         ###
            
    #         rhoB = np.zeros([self.NM,self.NM], dtype=np.complex128)
    #         probs_ib = []
    #         for Ek,EkD in zip(Eks,EksD):
    #             Ek_rhoB_EkD = Ek@rhoB_tm1@EkD
    #             probs_ib.append(np.trace(Ek_rhoB_EkD).real)
    #             rhoB += Ek_rhoB_EkD
            
    #         probs.append(probs_ib)
        
    #     probs = np.array(probs)
        
    #     if shots==None: shots = self.shots
    #     if shot_rng==None: shot_rng = self.shot_rng
    #     if type(shot_rng) is int: shot_rng = np.random.default_rng(shot_rng)

    #     return self.outlayer.deriv_ana(theta.out, probs, ish, shots=shots, shot_rng=shot_rng)
    

    #deprecated:
    # def deriv_fd(self, theta:np.ndarray,xin:np.ndarray,i:int,eps:float=1.e-7):
    #     """Evaluate the circuit with a shift in parameter i to compute the partial derivative of the expectation values with 
    #     respect to parameter theta_i, using the forward difference method.

    #     Args:
    #         theta (numpy.array): Trainable parameters.
    #         xin (numpy.array): Input data. Its shape must be (nT,nE)
    #         i (int): Index of the parameter to compute the partial derivative.
    #         eps (float, optional): Absolute step size of numerical approximation of the derivative. Defaults to 1.e-7.

    #     Returns:
    #         float: QRNN evaluation using [theta_ps], being theta_ps the original set parameters with theta[i]+eps.
    #     """

    #     # one-point finite difference with respect to theta_i
    #     # THETA_PS
    #     theta_ps = np.copy(theta); theta_ps[i] += eps
    #     # evaluate with theta_ps
   
    #     return self.evaluate(theta_ps,xin,shots=0)


    # #deprecated:
    # def grad_fd(self, theta:np.ndarray,xin:np.ndarray, client:Union[distributed.client.Client,None]=None, eps:float=1.e-7):
    #     """Gradient of circuit outputs using the forward differences method.
    #     TODO: add simulated sampling noise.

    #     Args:
    #         theta (numpy.array): A bias plus trainable parameters for encoding and evolution unitaries. params = [b] + [theta] (order matters).
    #         xin (numpy.array): Input data. Its shape must be (nT,nE)
    #         client (distributed.client.Client, optional): Dask client, must be initialized before running the python program. Defaults to None.
    #                                                       If None, no distribution of gradient components is accomplished.
    #         eps (float, optional): Absolute step size of numerical approximation of the derivative. Defaults to 1.e-7.

    #     Returns:
    #         numpy.array: Gradient of the circuit expectation values every time step.
    #     """

    #     if client is not None:
    #         grads_arr = [client.submit(self.deriv_fd, theta,xin,j,eps, pure=False) for j in range(self.Nparams)]
    #         cost_ps = client.gather(grads_arr)
    #     else:
    #         cost_ps = [self.deriv_fd(theta, xin, j, eps) for j in range(self.Nparams)]

    #     evalu = self.evaluate(theta,xin, shots=0)
    #     return np.transpose((cost_ps-evalu)/eps)


    #deprecated:
    # def grad_psr(self, theta:np.ndarray, xin:np.ndarray, client:Union[distributed.client.Client,None]=None, shots:Union[int,None]=None,shot_rng:Union[int,np.random.Generator,None]=None):
    #     """Gradient of circuit outputs using the Parameter Shift Rule.

    #     Args:
    #         theta (numpy.array): Trainable parameters.
    #         xin (numpy.array): Input data. Its shape must be (nT,nE)
    #         client (Union[distributed.client.Client,None], optional): Dask client, must be initialized before running the python program. Defaults to None.
    #                                                                   If None, no distribution of gradient components is accomplished.
    #         shots (Union[int,None], optional): Number of shots for simulated sampling noise. Defaults to None.
    #                                            If None, the number is defined in the constructor; else, the argument value is considered.
    #         shot_rng (Union[int,np.random.Generator,None], optional): random generator or seed for sampling noise. Defaults to None.
    #                                                                   If None, the number is defined in the constructor; else, the argument value is considered.

    #     Returns:
    #         numpy.array: Gradient of the circuit expectation values for every time step. shape (nT,Nparams)
    #     """

    #     if type(theta) is not emcParameters:
    #         theta = self.array_to_emcParameters(theta)

    #     if shots==None: shots = self.shots
    #     if shot_rng==None: shot_rng = self.shot_rng
    #     if type(shot_rng) is int: shot_rng = np.random.default_rng(shot_rng)

    #     if client is not None:
    #         grads_arr = [client.submit(self.psr1_encode, theta,xin, j,  shots=shots, shot_rng=shot_rng, pure=False) for j in range(0,self.encoder.Nparams)]
    #         #print('grad1 finished')
    #         grad1 = np.array(client.gather(grads_arr))
    #         #print('gather grad1 finished')
    #         grads_arr = [client.submit(self.psr1_evolve, theta,xin, j,  shots=shots, shot_rng=shot_rng, pure=False) for j in range(0,self.evolver.Nparams)]
    #         #print('grad2 finished')
    #         grad2 = np.array(client.gather(grads_arr))
    #         #print('gather grad2 finished')

    #         if self.outlayer.Nparams > 0:
    #             grad_arr = [client.submit(self.psr1_out, theta,xin, j,  shots=shots, shot_rng=shot_rng, pure=False) for j in range(0,self.outlayer.Nparams)]
    #             #print('grad3 finished')
    #             grad3 = np.array(client.gather(grad_arr))
    #             #print('gather grad3 finished')
    #         else:
    #             grad3 = np.zeros((0,self.nT), dtype=np.float64)

        
    #     else:
    #         grad1 = [self.psr1_encode(theta,xin, j,  shots=shots, shot_rng=shot_rng) for j in range(0,self.encoder.Nparams)]
    #         grad1 = np.array(grad1)
    #         grad2 = [self.psr1_evolve(theta,xin, j,  shots=shots, shot_rng=shot_rng) for j in range(0,self.evolver.Nparams)]
    #         grad2 = np.array(grad2)
    #         if self.outlayer.Nparams > 0: 
    #             grad3 = [self.psr1_out(theta,xin, j,  shots=shots, shot_rng=shot_rng) for j in range(0,self.outlayer.Nparams)]
    #             grad3 = np.array(grad3)
    #         else:
    #             grad3 = np.zeros((0,self.nT), dtype=np.float64)

    #     return np.vstack((np.array(grad1),np.array(grad2),np.array(grad3)))



# Here it makes sense to define classes with predefined operators; these will be the children of the parent class, which supports any set of operators.


# #deprecated
# class emulator_ext(emulator):
#     """EXTended class for emulation of Quantum Recurrent Neural Network.
#        It allows the monitorization of properties along the network.
#     """

#     def monitor(self, theta:Union[emcParameters, jnp.ndarray, list], x:Union[jnp.ndarray, list], shots:Union[int,None]=None, shot_rng:Union[int,jax.Array,None]=None,
#                 global_mag:list=[],sysE_mag:list=[],sysM_mag:list=[]):
#         """Emulation of QRNN. It takes multidimensional data for each time step and this method returns the expectation values every
#         time step after Density Matrix emulation. This method uses an Operator-Sum Representation for reducing memory and time requirements.

#         Args:
#             theta (Union[emcParameters, jax.numpy.ndarray, list]): Trainable parameters for encoding and evolution unitaries. Order: see 'encode' and 'evolve' methods.
#             x (Union[jax.numpy.ndarray, list]): Input data. Its shape must be (nT,nE)
#             shots (Union[int,None], optional): Number of shots for simulated sampling noise. Defaults to None.
#                                                If None, the number is defined in the constructor; else, the argument value is considered.
#             shot_rng (Union[int,jax.Array,None], optional): random generator or seed for sampling noise. Defaults to None.
#                                                             If None, the number is defined in the constructor; else, the argument value is considered.
#             global_mag (list): list of magnitudes (type 'magnitude') to monitor the full system during the evolution of QRNN.
#             sysE_mag (list): list of magnitudes (type 'magnitude') to monitor the system E during the evolution of QRNN.
#             sysM_mag (list): list of magnitudes (type 'magnitude') to monitor the system M during the evolution of QRNN.

#         Returns:
#             jax.numpy.array: An array of expectation values for every time step.
#         """

#         if type(theta) is not emcParameters:
#             theta = self.array_to_emcParameters(theta)


#         Ut = self.evolver(theta.evolve,tensor=False)
#         UtH = np.conjugate(Ut).T

#         probs = []

#         rhoB = np.zeros([self.NM,self.NM]); rhoB[0,0] = 1.

#         # create dictionaries of magnitudes
#         global_monitor = {magn.__class__.__name__:[] for magn in global_mag}
#         sysE_monitor = {magn.__class__.__name__:[] for magn in sysE_mag}
#         sysM_monitor = {magn.__class__.__name__:[] for magn in sysM_mag}

#         for ib in range(len(x)):
#             sA = self.encoder(x[ib], theta.encode)
#             rhoA = np.outer(sA,np.conjugate(sA))

#             # density matrix expansion
#             rho = np.kron(rhoA,rhoB)
#             # evolution
#             rho = Ut@rho@UtH

#             # density matrix expansion
#             rho = np.kron(rhoA,rhoB)
#             # evolution
#             rho = Ut@rho@UtH

#             # global density matrix tensorization
#             rhoT = rho.reshape(self.NE,self.NM,self.NE,self.NM)
#             # system B reduced density matrix
#             rhoB = np.sum(np.array([rhoT[i,:,i,:] for i in range(self.NE)]), axis=0)
#             # system A reduced density matrix
#             rhoA = np.sum(np.array([rhoT[:,j,:,j] for j in range(self.NM)]), axis=0)

#             # global quantum magnitudes
#             for magn in global_mag:
#                 global_monitor[magn.__class__.__name__].append(magn(rho))
#             # system E quantum magnitudes
#             for magn in sysE_mag:
#                 sysE_monitor[magn.__class__.__name__].append(magn(rhoA))
#             # system M quantum magnitudes
#             for magn in sysM_mag:
#                 sysM_monitor[magn.__class__.__name__].append(magn(rhoB))
            
#             # output probabilities
#             probs_ib = np.diag(rhoA).real
#             probs.append(probs_ib)


#         if shots==None: shots = self.shots
#         if shot_rng==None: shot_rng = self.shot_rng
#         if type(shot_rng) is int: shot_rng = np.random.default_rng(shot_rng)

#         return self.outlayer(theta.out, np.array(probs), shots=shots, shot_rng=shot_rng), global_monitor, sysE_monitor, sysM_monitor