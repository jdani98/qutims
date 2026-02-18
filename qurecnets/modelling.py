# -*- coding: utf-8 -*-

"""
 Title: QRNN MODELLING.
 Description: This module contains classes for training and inference.

Created (current version) 12/02/2026
@author: jdviqueira

Copyright 2026 José Daniel Viqueira
"""

from typing import Union
import copy
import time
import sys, logging, traceback

import h5py
import pickle

import jax
import jax.numpy as jnp
from jax.tree_util import register_pytree_node_class
from functools import partial

import optax
import orbax.checkpoint as ocp

import numpy as np

import qurecnets
from qurecnets.networks import QuantumRecurrentNet, EMCNet, emcParameters
from qurecnets.utils import get_unique_filenames, save_dict_to_h5, save_process_info, load_dict_from_h5

import time
import os




def prepare_data(datfile:str, network:QuantumRecurrentNet, wout:Union[list,np.ndarray], partitions:tuple=(0.6,0.2,None), ddist_seed:int=0, trval_choice:Union[list,None]=None, norm_factor:float=np.pi/2., normalize:bool=True):
    """
    Function to prepare data for training and validation.
    The data file must contain the time series in the following format. It must contain data in columns:
            {t, x_1, x_2, ..., x_nV, y}
    where t is the timestamp, x1,...,xN are the input variables and y is the target variable.
    The data is split into training and validation sets according to the percentages
    defined by train_samples and val_samples.
    Args:
        datfile (str): Path to the data file. Extensions allowed: TXT, CSV, DAT and NPY.
        network (QuantumRecurrentNet): Quantum recurrent neural network.
        wout (Union[list,numpy.ndarray]): List of output points to compute the loss.
        partitions (tuple, optional): (portion for training, portion for validation, portion for test). Defaults to (0.6,0.2,None).
        ddist_seed (int, optional): Seed for random distribution of data into training and validation sets. Defaults to 0.
        trval_choice (Union[list,None], optional): Choose indices for training and validation sets. If not None, format must be [[list_of_train_sample_indices],[list_of_validation_sample_indices]]. Defaults to None.
        norm_factor (float, optional): Normalization factor for input data. Defaults to pi/2.
        normalize (bool, optional): If True, data is normalized to the range [-1,1] before applying the normalization factor.
                                    For having improved performance, it is highly recommended to normalize the data depending on the problem and set it to False. Defaults to True.
    """

    train_samples, val_samples, _ = partitions
    assert train_samples + val_samples <= 1.0, "train_samples + val_samples must be less or equal than 1.0"

    ddist_rng = np.random.default_rng(ddist_seed)

    if datfile.endswith('.txt') or datfile.endswith('.dat'):
        DATA = np.loadtxt(datfile)
    elif datfile.endswith('.csv'):
        DATA = np.loadtxt(datfile, delimiter=',')
    else:
        DATA = np.load(datfile)

    npoints, nseries = DATA.shape
    nV = nseries - 2 # number of input variables

    assert (nV==1) or (nV==network.nE), "Number of input variables must match network.nE. If not, number of input variables can only be 1 and multiple qubit data re-uploading is applied."
    
    nsamples = npoints//network.nT
    npoints = nsamples*network.nT
    thrown_points = npoints%network.nT
    if thrown_points > 0: print('[WARNING] Data points not multiple of nT. Last %i points are ignored.' %thrown_points)

    times_x = DATA[:,0].reshape(nsamples, network.nT) # timestamps of input sequences
    times_y = times_x[:,wout] # timestamps of target sequences
    seqcs_x = DATA[:npoints,1:-1]
    if nV==1 and network.nE>nV:
        seqcs_x = np.column_stack((seqcs_x,)*network.nE)
    seqcs_x = seqcs_x.reshape(nsamples,network.nT,network.nE) # input sequences before normalization
    seqcs_o = DATA[:,-1].reshape(nsamples,network.nT) # output sequences
    seqcs_y = seqcs_o[:,wout] # target sequences

    inout_max  = np.max((np.max(np.abs(seqcs_x)), np.max(np.abs(seqcs_y)))) if normalize else 1.0

    tr_nsamples = int(nsamples * train_samples)
    val_nsamples = int(nsamples * val_samples)
    trval_nsamples = tr_nsamples + val_nsamples

    if trval_choice is not None:
        assert len(trval_choice[0]) == tr_nsamples and len(trval_choice[1]) == val_nsamples
        tr_samples, val_samples = trval_choice
    else:
        val_samples = list(np.sort(ddist_rng.choice(range(trval_nsamples),val_nsamples,replace=False))) # samples for validation
        tr_samples  = [i for i in range(trval_nsamples) if i not in val_samples] # samples for training

    times_x_tr = times_x[tr_samples]/inout_max;                 times_x_val = times_x[val_samples]/inout_max
    times_y_tr = times_y[tr_samples]/inout_max;                 times_y_val = times_y[val_samples]/inout_max
    seqcs_xin_tr = norm_factor*seqcs_x[tr_samples]/inout_max;   seqcs_xin_val = norm_factor*seqcs_x[val_samples]/inout_max
    seqcs_y_tr = seqcs_y[tr_samples]/inout_max;                 seqcs_y_val = seqcs_y[val_samples]/inout_max


    return (tr_samples,val_samples), (times_x_tr, times_y_tr, seqcs_xin_tr, seqcs_y_tr, times_x_val, times_y_val, seqcs_xin_val, seqcs_y_val)
    


def prepare_testdata(datfile:str, network:QuantumRecurrentNet, wout:Union[list,np.ndarray], partitions:tuple=(None,None,0.2), ddist_seed:int=0, test_choice:Union[list,np.ndarray,None]=None, norm_factor:float=np.pi/2., normalize:bool=True):
    """
    Function to prepare data for test. It returns both simple and sliding window datasets.
    The data file must contain the time series in the following format. It must contain data in columns:
            {t, x_1, x_2, ..., x_nV, y}
    where t is the timestamp, x1,...,xN are the input variables and y is the target variable.
    The data is split into training and validation sets according to the percentages
    defined by train_samples and val_samples.
    Computation with irregular wout is not supported.
    Args:
        datfile (str): Path to the data file. Extensions allowed: TXT, CSV, DAT and NPY.
        network (QuantumRecurrentNet): Quantum Recurrent Neural Network.
        wout (Union[list,numpy.ndarray]): List of output points to compute the loss. It can only contain numbers from -Nwout to -1.
        partitions (tuple, optional): (portion for training, portion for validation, portion for test). Defaults to (None,None,0.2).
        ddist_seed (int, optional): Seed for random distribution of data into training  and validation sets. Defaults to 0.
        test_choice (Union[list,None], optional): Choose indices for test set. This subset must contain samples strictly after training and validation times,
                                                  so that the test set is a generalization to future. Defaults to None.
        norm_factor (float, optional): Normalization factor for input data. Defaults to pi/2.
        normalize (bool, optional): If True, data is normalized to the range [-1,1] before applying the normalization factor.
                                    For having improved performance, it is highly recommended to normalize the data depending on the problem and set it to False. Defaults to True.
    """

    train_samples, val_samples, test_samples = partitions
    assert test_samples <= 1.0 and train_samples+val_samples <= 1.0, "test_samples and train_samples+val_samples must be less or equal than 1.0"

    ddist_rng = np.random.default_rng(ddist_seed)

    if datfile.endswith('.txt') or datfile.endswith('.dat'):
        DATA = np.loadtxt(datfile)
    elif datfile.endswith('.csv'):
        DATA = np.loadtxt(datfile, delimiter=',')
    else:
        DATA = np.load(datfile)

    npoints, nseries = DATA.shape
    nV = nseries - 2 # number of input variables

    assert (nV==1) or (nV==network.nE), "Number of input variables must match network.nE. If not, number of input variables can only be 1 and multiple qubit data re-uploading is applied."

    Nwout = len(wout)
    if list(wout) != list(range(-Nwout,0)): print('[WARNING] wout can only contain numbers from -Nwout to -1.')
    
    nsamples = npoints//network.nT
    npoints = nsamples*network.nT
    thrown_points = npoints%network.nT
    if thrown_points > 0: print('[WARNING] Data points not multiple of nT. Last', thrown_points, 'points are ignored.')

    times_x = DATA[:npoints,0].reshape(nsamples, network.nT) # timestamps of input sequences
    times_y =  times_x[:,wout] # timestamps of target sequences
    seqcs_x = DATA[:npoints,1:-1]
    if nV==1 and network.nE>nV:
        seqcs_x = np.column_stack((seqcs_x,)*network.nE)
    seqcs_x = seqcs_x.reshape(nsamples,network.nT,network.nE) # input sequences before normalization
    seqcs_o = DATA[:npoints,-1].reshape(nsamples,network.nT) # output sequences
    seqcs_y =   seqcs_o[:,wout] # target sequences

    inout_max  = np.max((np.max(np.abs(seqcs_x)), np.max(np.abs(seqcs_y)))) if normalize else 1.0

    tr_nsamples = int(nsamples * train_samples) # TRVAL% for training and validation
    val_nsamples = int(nsamples * val_samples) #VAL% for validation in training + validation set
    trval_nsamples = tr_nsamples + val_nsamples # total number of samples for training and validation
    test_nsamples = nsamples - trval_nsamples

    if test_choice is None:
        test_samples = list(range(trval_nsamples, nsamples))
    else:
        assert all(trval_nsamples <= index < nsamples for index in test_choice)
        test_samples = test_choice

    trval_npoints = trval_nsamples * network.nT

    times_x_tst = times_x[trval_nsamples:]/inout_max
    times_y_tst = times_y[trval_nsamples:]/inout_max
    seqcs_xin_tst = norm_factor*seqcs_x[trval_nsamples:]/inout_max
    seqcs_y_tst = seqcs_y[trval_nsamples:]/inout_max

    times_x_slided = np.copy(times_x_tst)
    times_y_slided = np.copy(times_y_tst)
    seqcs_xin_slided = np.copy(seqcs_xin_tst)
    seqcs_y_slided = np.copy(seqcs_y_tst)

    new_Nwout = np.gcd(network.nT,Nwout)
    if new_Nwout != Nwout: print('[INFO] sliding_window adjusted Nwout from ', Nwout, ' to ', new_Nwout, ' because just GCD with nT=', network.nT, ' can fill all time steps.')
    for partition in range(1,network.nT//new_Nwout):
        times_x_slided = np.concatenate([times_x_slided, DATA[trval_npoints:npoints,0][partition*new_Nwout:-(network.nT-partition*new_Nwout)].reshape(test_nsamples-1,network.nT)/inout_max])
        times_y_slided = np.concatenate([times_y_slided, DATA[trval_npoints:npoints,0][partition*new_Nwout:-(network.nT-partition*new_Nwout)].reshape(test_nsamples-1,network.nT)[:,wout]/inout_max])
        seqcs_xin_slided = np.vstack([seqcs_xin_slided, norm_factor*np.column_stack((DATA[trval_npoints:npoints,1:-1],)*network.nE)[partition*new_Nwout:-(network.nT-partition*new_Nwout)].reshape(test_nsamples-1,network.nT, -1)/inout_max])
        seqcs_y_slided = np.concatenate([seqcs_y_slided, DATA[trval_npoints:npoints,-1][partition*new_Nwout:-(network.nT-partition*new_Nwout)].reshape(test_nsamples-1,network.nT)[:,wout]/inout_max])
    
    
    return (test_samples), (times_x_tst, times_y_tst, seqcs_xin_tst, seqcs_y_tst, times_x_slided, times_y_slided, seqcs_xin_slided, seqcs_y_slided)




_default_opt = optax.adam(0.001)

@register_pytree_node_class
class Trainer:
    def __init__(self,
                 network:QuantumRecurrentNet,
                 lossf:qurecnets.lossfs.lossfun,
                 wout:Union[list,jnp.ndarray,int],
                 datfile:str,
                 partitions:tuple=(0.70,0.15,0.15),
                 ddist_seed:int=0,
                 norm_factor:float=np.pi/2.,
                 normalize:bool=True,
                 modelID:str = None,
                 origID:str = None,
                 main_seed:Union[jax.Array,int]=0,
                 optimizer_name:str='adam',
                 optimizer_args:dict={'learning_rate':0.1},
                 param_init:Union[np.ndarray,None]=None,
                 epochs:int=100, grad:str='autodiff',
                 shuffle:bool=False,
                 costf:qurecnets.lossfs.lossfun=None,
                 shuf_seed:Union[jax.Array,int]=0,
                 batch_size:int=1,
                 early_stop:Union[int,float] = np.inf,
                 shots:int=None,
                 eps:float=1.e-7):
        """
        Class for training QRNN networks.
        Args:
            network (qurecnets.networks.QuantumRecurrentNet): Quantum Recurrent Neural Network.
            lossf (qurecnets.lossfs.lossfun): Loss function used to compute gradients.
            wout (Union[list,jax.numpy.ndarray,int]): List of output points to compute the loss.
            datfile (str): Path to the data file. Extensions allowed: TXT, CSV, DAT and NPY.
            partitions (tuple, optional): Tuple containing portions of data for training, validation, and testing. Defaults to (0.6, 0.2, None).
            ddist_seed (int, optional): Seed for random distribution of data into training  and validation sets.
                                                             If None or int, a new numpy default generator is instantiated with the given seed. Defaults to 0.
            norm_factor (float, optional): Normalization factor for input data. Defaults to pi/2.
            normalize (bool, optional): If True, data is normalized to the range [-1,1] before applying the normalization factor. Defaults to True.
            modelID (str, optional): Model ID. If None, a unique ID is generated based on the current UNIX time in nanoseconds. Defaults to None.
            origID (str, optional): Original ID. If None, the original ID is assumed to be modelID.
            main_seed (Union[int,None], optional): Main class' random number seed. Defaults to 0.
            optimizer_name (optax._src.base.GradientTransformationExtraArgs, optional): Optimizer for training. Defaults to Adam.
            optimizer_args (dict): Dictionary with the optimizer arguments. Optax' optimizers are not classes from which we can revover their initial configuration.
            param_init (Union[jax.numpy.ndarray,None], optional): Initial parameters for training. If None, random parameters are generated with rng. Defaults to None.
            epochs (int, optional): Number of training epochs. Defaults to 100.
            grad (str, optional): Set gradient computation method in {'fd','autodiff','psr'}. Defaults to 'autodiff' (#TODO - 27/1/26 - only autodiff is allowed now; enable other methods)
            shuffle (bool, optional): If True, data (mini_batches) is shuffled before each epoch. Defaults to False.
            costf (Union[qurecnets.lossfs.lossfun,None], optional): Cost function used for validation. If None, the loss function is used. Defaults to None.
            shuf_seed (Union[int, jax.Array, None], optional): Seed for data shuffling. Defaults to 0.
            batch_size (int, optional): Batch size for training. Defaults to 1.
            early_stop (Union[int,float], optional): Number of epochs with no improvement after which training will be stopped. Defaults to np.inf.
            shots (int, optional): Number of shots for simulated sampling noise. 0 shots means no shots, exact outputs. Defaults to None.
            eps (float, optional): Small value for numerical gradient approximation. Defaults to 1.e-7.
        """

        ARGS = dict(locals())
        ARGS.pop('self', None)
        ARGS.pop('__class__', None)
        ARGS['network'] = network.info
        ARGS['lossf'] = lossf.info
        ARGS['costf'] = costf.info
        
        self.network = network
        self.lossf = lossf

        if type(wout) == int:
            self.wout = jnp.arange(-wout,0, dtype=int)
        elif type(wout) is list:
            self.wout = jnp.array(wout, dtype=int)
        else:
            self.wout = wout
        

        self.datfile = datfile
        assert partitions[0]+partitions[1] <= 1.0, "train_samples + val_samples must be less or equal than 1.0"
        self.partitions = partitions
        self.train_samples, self.val_samples, self.test_samples = partitions

        self.ddist_seed = ddist_seed
        
        self.norm_factor = norm_factor
        self.normalize = normalize

        instance_time = time.time_ns()

        if isinstance(modelID,type(None)):
            self.modelID = str(instance_time)
        else:
            self.modelID = modelID
        
        if isinstance(origID,type(None)):
            self.origID = modelID
        else:
            self.origID = origID

        self.main_seed = main_seed
        self.main_key = jax.random.PRNGKey(main_seed)

        self.optimizer_name = optimizer_name
        self.optimizer_args = optimizer_args

        self.optimizer = getattr(optax, optimizer_name)(**optimizer_args) # getattr(optax, "adam") is the same as calling optax.adam

        if param_init is not None:
            self.param_init = param_init
        else:
            self.param_init = self.network.getRndParameters()
            
            print('[WARNING] Random parameters generated by QuantumRecurrentNet class do not use the rng-gen state initialized here! Instead they use that defined in network instantiation.')
        
        self.params = self.param_init

        self.epochs = epochs
        self.grad = grad
        self.shuffle = shuffle
        if costf is None:
            self.costf = lossf
        else:
            self.costf = costf
        
        self.shuf_seed = shuf_seed
        self.shuf_key = jax.random.PRNGKey(shuf_seed)

        self.batch_size = batch_size
        self.early_stop = early_stop
        self.shots = shots
        self.eps = eps


        self.opt_state = self.optimizer.init(self.param_init)
        self.current_epoch = 0
        self.plateau = 0

        self.run_counter = 0

        ATTRS = {name: getattr(self,name) for name in ['train_samples','val_samples','test_samples','run_counter','origID']}
        self.info = {'_class_':self.__class__.__name__, '_args_': ARGS, '_attrs_':ATTRS}
    


    def loss_batch(self, theta:jnp.ndarray,xin:jnp.ndarray, yref:jnp.ndarray, wout:Union[list,jnp.ndarray], shots:Union[int,None]=None):
        """ Loss evaluated on theta.
        This method does not allow weight format of original class.

        Args:
            theta (jax.numpy.ndarray): Set of trainable parameters.
            xin (jax.numpy.ndarray): Input data. Its shape must be (nsamples,nT,nE)
            yref (jax.numpy.ndarray): Output reference data. Its shape must be (nsamples,nT)
            wout (Union[list,jax.numpy.ndarray]): List of output points to compute the loss.
            shots (Union[int,None], optional): (Not supported v0.4.0) Number of shots for simulated sampling noise.
                                               If None, the number is defined in the constructor; else, the argument value is considered. Defaults to None.
        """
        theta = self.network.array_to_emcParameters(theta)

        yref_wout = yref[:,wout]

        y_theta = jax.vmap(self.network.__call__, in_axes=(None,0))(theta,xin)[:,wout] # avoid loop by using vmap #TODO: add shots argument and in_axes=(None,0,None)

        loss_theta = self.lossf(y_theta.flatten(), yref_wout.flatten())

        return loss_theta
    

    @partial(jax.jit, static_argnums=(0))
    def loss_batch_compiled(self, theta:jnp.ndarray,xin:jnp.ndarray, yref:jnp.ndarray, wout:Union[list,jnp.ndarray], shots:Union[int,None]=None):
        return self.loss_batch(theta,xin,yref,wout,shots)
        

    #deprecated:
    # def loss_fd(self,theta:np.ndarray,xin:np.ndarray, yref:np.ndarray, ish:int, wout:Union[list,np.ndarray], eps:float=1.e-7):
    #     """Loss after finite difference shift in a single parameter.
    #     This method does not allow weight format of original class.
    #     Shots are not allowed due to their limited numerical precision.

    #     Args:
    #         theta (numpy.ndarray): Set of trainable parameters.
    #         xin (numpy.ndarray): Input data. Its shape must be (nsamples,nT,nE).
    #         yref (numpy.ndarray): Output reference data. Its shape must be (nsamples,nT).
    #         ish (numpy.array): Parameter to shift.
    #         wout (Union[list,numpy.ndarray]): List of output points to compute the loss.
    #         eps (float, optional): Absolute step size of numerical approximation of the derivative. Defaults to 1.e-7.

    #     Returns:
    #         numpy.ndarray: Gradient of the circuit expectation values every time step.
    #     """

    #     theta_ps = np.copy(theta); theta_ps[ish] += eps
    #     theta_ps = self.network.array_to_emcParameters(theta_ps)

    #     yref_wout = yref[:,wout]
    #     y_theta_ps = np.zeros_like(yref_wout)
    #     for isamp, xin_samp in enumerate(xin):
    #         y_theta_ps[isamp] = self.network.__call__(theta_ps,xin_samp)[wout]

    #     loss_theta_ps = self.lossf(y_theta_ps.flatten(), yref_wout.flatten())

    #     return loss_theta_ps
    

    #deprecated:
    # def loss_grad_fd(self,theta:np.ndarray,xin:np.ndarray, yref:np.ndarray, wout:Union[list,np.ndarray], client:Union[distributed.client.Client,None]=None, eps:float=1.e-7):
    #     """Gradient of circuit outputs using the forward differences method.
    #     This method does not allow weight format of original class.
    #     Shots are not allowed due to their limited numerical precision.
    #     #TODO: Enable simulated sampling noise with finite differences.

    #     Args:
    #         theta (numpy.ndarray): Set of trainable parameters.
    #         xin (numpy.ndarray): Input data. Its shape must be (nsamples,nT,nE)
    #         yref (numpy.ndarray): Output reference data. Its shape must be (nsamples,nT)
    #         wout (Union[list,numpy.ndarray]): List of output points to compute the loss.
    #         client (Union[distributed.client.Client,None], optional): Dask client, must be initialized before running the python program. Defaults to None.
    #                                                                   If None, no distribution of gradient components is accomplished.
    #         eps (float, optional): Absolute step size of numerical approximation of the derivative. Defaults to 1.e-7.

    #     Returns:
    #         numpy.ndarray: Gradient of the circuit expectation values every time step.
    #     """

    #     if type(wout) == int:
    #         wout = list(range(-wout,0))

    #     if client is not None:
    #         losses_ps_arr = [client.submit(self.loss_fd, theta,xin,yref,j,wout,eps, pure=False) for j in range(self.network.Nparams)]
    #         losses_ps = np.array(client.gather(losses_ps_arr))
        
    #     else:
    #         losses_ps = np.array([self.loss_fd(theta,xin,yref,j,wout,eps) for j in range(self.network.Nparams)])
        
    #     theta = self.network.array_to_emcParameters(theta)

    #     yref_wout = yref[:,self.wout]
    #     yb = np.zeros_like(yref_wout)
    #     for isamp, xin_samp in enumerate(xin):
    #         yb[isamp] = self.network.__call__(theta,xin_samp)[wout]

    #     losss = np.array([self.lossf(yb.flatten(), yref_wout.flatten())]*self.network.Nparams)

    #     grad = (losses_ps-losss)/eps

    #     return grad
    

    #deprecated
    # def loss_grad_psr(self,theta:np.ndarray,xin:np.ndarray, yref:np.ndarray, wout:Union[list,np.ndarray], client:Union[distributed.client.Client,None]=None, shots:int=None):
    #     """Gradient of circuit outputs using the Parameter Shift Rule method.
    #     This method does not allow weight format of original class.
    #     Shots are not allowed due to their limited numerical precision.

    #     Args:
    #         theta (numpy.ndarray): Set of trainable parameters.
    #         xin (numpy.ndarray): Input data. Its shape must be (nsamples,nT,nE)
    #         yref (numpy.ndarray): Output reference data. Its shape must be (nsamples,nT)
    #         client (Union[distributed.client.Client, None], optional): Dask client, must be initialized before running the python program. Defaults to None.
    #                                                                    If None, no distribution of gradient components is accomplished.
    #         shots (int, optional): Number of shots for simulated sampling noise. Defaults to None.
    #                                If None, the number is defined in the constructor; else, the argument value is considered.

    #     Returns:
    #         numpy.array: Gradient of the circuit expectation values every time step.
    #     """

    #     if type(wout) == int:
    #         wout = list(range(-wout,0))
    #     Nwout = len(wout)

    #     nsamples,_,_ = xin.shape
    #     grad_psr = np.zeros((self.network.Nparams,nsamples,Nwout))
    #     yb = np.zeros((nsamples,Nwout))

    #     for isamp,xin_samp in enumerate(xin):
    #         grad_psr[:,isamp,:] = self.network.grad_psr(theta, xin_samp, client=client, shots=shots)[:,wout]
    #         yb[isamp,:] = self.network.__call__(theta,xin_samp, shots=0)[wout]

    #     yref = yref[:,wout].flatten()
    #     yb = yb.flatten()
    #     loss_grad_psr = np.array([self.lossf.loss_deriv(yb, yref, deriv_psr.flatten()) for deriv_psr in grad_psr])

    #     return loss_grad_psr

    

    # def autograd(self,theta:np.ndarray,xin:np.ndarray, yref:np.ndarray, wout:Union[list,np.ndarray]):
    #     """Gradient of circuit outputs using JAX's autodiff.
    #     This method does not allow weight format of original class.
    #     Shots are not allowed due to their limited numerical precision.

    #     Args:
    #         theta (jax.numpy.ndarray): Set of trainable parameters.
    #         xin (jax.numpy.ndarray): Input data. Its shape must be (nsamples,nT,nE)
    #         yref (jax.numpy.ndarray): Output reference data. Its shape must be (nsamples,nT)

    #     Returns:
    #         jax.numpy.ndarray: Gradient of the circuit expectation values every time step.
    #     """

    #     if type(wout) == int:
    #         wout = list(range(-wout,0))
        
        
    #     losses_ps = np.array([self.loss_fd(theta,xin,yref,j,wout,eps) for j in range(self.network.Nparams)])
        
    #     theta = self.network.array_to_emcParameters(theta)

    #     yref_wout = yref[:,self.wout]
    #     yb = np.zeros_like(yref_wout)
    #     for isamp, xin_samp in enumerate(xin):
    #         yb[isamp] = self.network.__call__(theta,xin_samp)[wout]

    #     losss = np.array([self.lossf(yb.flatten(), yref_wout.flatten())]*self.network.Nparams)

    #     grad = (losses_ps-losss)/eps

    #     return grad


    def compute_cost(self,theta:jnp.ndarray,xin:jnp.ndarray, yref:jnp.ndarray, wout:Union[list,jnp.ndarray,int,None]=None, shots:int=None):
        """Score function: function for cost function of training or validation dataset.

        Args:
            theta (jax.numpy.ndarray): Set of trainable parameters.
            xin (jax.numpy.ndarray): Input data. Its shape must be (Nsamples,nT,nE)
            yref (jax.numpy.ndarray): Output reference data. Its shape must be (Nsamples,nT)
            shots (int, optional): (Not supported v0.4.0) Number of shots for simulated sampling noise. Defaults to None.
                                   If None, the number is defined in the constructor; else, the argument value is considered.

        Returns:
            float: Loss.
        """

        if type(wout) == type(None):
            wout = self.wout
        if type(wout) == int:
            wout = list(range(-wout,0))
        
        yref_wout = yref[:,wout]
        yb = np.zeros_like(yref_wout)

        yb = jax.vmap(self.network.__call__, in_axes=(None,0))(theta,xin)[:,wout] # avoid loop by using vmap #TODO: add shots argument and in_axes=(None,0,None)
        cost = self.costf(yb.flatten(), yref_wout.flatten())

        return cost
    


    @partial(jax.jit, static_argnums=(0))
    def autograd(self,params,xsamples,ysamples):
        """ Update parameters with gradient descent method.

        Args:
            params (jax.numpy.ndarray): Array of trainable parameters.
            xsamples (jax.numpy.ndarray): Batch input samples. shape (nT,nE,).
            ysamples (jax.numpy.ndarray): Batch output reference. shape (nT,).
        """
        
        return jax.grad(self.loss_batch, argnums=0)(params, xsamples, ysamples, self.wout)



    #@partial(jax.jit, static_argnums=(0))
    def update_params(self,opt_state,params,xsamples,ysamples):
        """ Update parameters with gradient descent method.

        Args:
            opt_state (tuple): State of gradient descent optimizer.
            params (jax.numpy.ndarray): Array of trainable parameters.
            xsamples (jax.numpy.ndarray): Batch input samples. shape (nT,nE,).
            ysamples (jax.numpy.ndarray): Batch output reference. shape (nT,).
        
        Return:
            tuple, jax.numpy.ndarray, jax.numpy.ndarrray: Optimizer state, updated parameters and gradient.
        """
        grads = self.autograd(params, xsamples, ysamples)

        updates, opt_state = self.optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        
        return opt_state, params, grads



    def save_ckp(self, path, it=0):
        # Orbax handles the file creation safely across processes
        #checkpointer = ocp.StandardCheckpointer()
        checkpointer = ocp.CheckpointManager(os.path.abspath(path),
                                             item_names=('state',),
                                             #ocp.StandardCheckpointer(), 
                                             options=ocp.CheckpointManagerOptions(max_to_keep=1, create=True))
        
        # We save 'self' because it is a registered PyTree!
        # This includes params, opt_state, and the metadata in aux_data.
        # It also handles gradients if you choose to include them.
        #checkpointer.save(path, self)
        checkpointer.save(it, args=ocp.args.Composite(state=ocp.args.StandardSave(self)))
        checkpointer.wait_until_finished()



    def fit(self, runID:Union[str,None]=None, path:str='', save_object:bool=True, save_hdf5:bool=True, saveshuffle:bool=False, loadshuffle:Union[jnp.ndarray,list,None]=None, trval_choice:Union[list,jnp.ndarray,None]=None, checkpoint:Union[int,float]=jnp.inf, verbose:int=0, saveparam:Union[bool,int]=False, savegrad:Union[bool,int]=False, savegradN:Union[bool,int]=False, saveloss:bool=False, savecost:bool=True):
        """ Method for running training.
            As it is a long process, this routine is intended to allow the user save every useful information for the sake of reproducibility and recovery.
            #TODO: compute_phys_info
        Args:
            runID (Union[str,None], optional): Identifier for the training process. If None, it counts the number of runs after one class instantiation. Defaults to None.
            #client (Union[distributed.client.Client,None], optional): Dask client, must be initialized before running the python program. Defaults to None.
            #                                                          If None, no distribution of gradient components is accomplished. 
            # client:Union[distributed.client.Client,None]=None
            path (str, optional): Path to SAVE hdf5, pkl and log files if saving is enabled. If directory it must end with '/'. Defaults to ''.
            save_object (bool, optional): If True, saves the training object as a pickle file. Defaults to True.
            save_hdf5 (bool, optional): If True, saves the training configuration as a hdf5 file. Defaults to True.
            saveshuffle (bool, optional): If True, saves the shuffle indices to a csv file. Defaults to False.
            loadshuffle (Union[jax.numpy.ndarray,list,None], optional): Load shuffle indices. Defaults to None.
            trval_choice (Union[list,njax.numpyp.ndarray,None], optional): List of indices to be used as validation set. If not None, format must be [[list_of_train_sample_indices],[list_of_validation_sample_indices]]. Defaults to None.
                                                                           If None, they are generated here randomly.
            checkpoint (Union[int,float], optional): Number of epochs between checkpoints. If inf, no checkpoints are saved. Defaults to inf.
            verbose (int, optional): Verbose level. Prints different information to log file depending on the level. Defaults to False.
            saveparam (Union[bool,int], optional): If True (>0), save the parameters set every sample (batch) when 2, and every epoch when 1. Defaults to False.
            savegrad (Union[bool,int], optional): If True (>0), save the gradient at every sample (batch) when 2, and every epoch when 1. Defaults to False.
            savegradN (Union[bool,int], optional): If True (>0), save the norm of the gradient at every sample (batch) when 2, and every epoch when 1. Defaults to False.
            saveloss (bool, optional): If True, save the loss every sample (batch). Defaults to False.
            savecost (bool, optional): If True, save the cost every epoch. Defaults to False.
        
        return:
            jax.numpy.ndarray: Solution parameters set.
        
        """

        ARGS = dict(locals())
        ARGS.pop('self', None)
        ARGS.pop('__class__', None)

        # 0. PREPARE FILE SAVING
        if jax.process_index() == 0:
            train_initime = time.time_ns()

            if runID is None:
                runID = self.run_counter
            
            runID_str = '-' + str(runID) if self.run_counter > 0 else ''
            
            hdf5_fname = path + 'tra' + self.modelID + runID_str + '.hdf5'
            logfname   = path + 'tra' + self.modelID + runID_str + '.log'
            objfname   = path + 'tra' + self.modelID

            hdf5_fname,logfname,objfname = get_unique_filenames([hdf5_fname,logfname,objfname])

            if verbose:
                logging.basicConfig(filename=logfname, level=logging.INFO,
                                format='%(asctime)s - %(levelname)s - %(message)s',
                                force=True, # Sometimes logger doesn't save files. This forces it to apply to the logfname.
                                )
                logger = logging.getLogger(__name__)
        

        if save_object:
            self.save_ckp(objfname,0)
        

        # 1. RUN OPTIMIZATION WITH EXCEPTION MANAGEMENT
        try:
            # 1.1. READ TRAINING AND VALIDATION DATA
            (tr_samples,val_samples), (_, _, seqcs_xin_tr, seqcs_y_tr, _, _, seqcs_xin_val, seqcs_y_val) = prepare_data(self.datfile, self.network, self.wout, partitions = (self.train_samples, self.val_samples, None), ddist_seed=self.ddist_seed, trval_choice=trval_choice, norm_factor=self.norm_factor, normalize=self.normalize)
            Ntr, _, _ = seqcs_xin_tr.shape
            nbatches = Ntr//self.batch_size + (Ntr%self.batch_size > 0)

            # 1.2. OUTPUT FILES CONFIGURATION
            if jax.process_index() == 0:
                config = {'run': {'_fun_':'fit',
                                  '_args_': ARGS, 
                                  '_vars_': {'init_time': train_initime,
                                             'tr_samples': tr_samples,
                                             'val_samples': val_samples,
                                             }}}
                config |= self.info

                if any([save_hdf5,savegrad,saveparam,saveloss,savecost,savegradN,saveshuffle,checkpoint!=jnp.inf]):
                    save_dict_to_h5(hdf5_fname, config)
                    save_dict_to_h5(hdf5_fname, {'version': '0.4.0'}) # !!!
                

                if savegrad:    grad_saver = save_process_info(hdf5_fname, 'run/_vars_/gradients')
                if saveparam:   param_saver = save_process_info(hdf5_fname, 'run/_vars_/parameters')
                if savegradN:   gradN_saver = save_process_info(hdf5_fname, 'run/_vars_/gradient_norms')
                if saveshuffle: shuffle_saver = save_process_info(hdf5_fname, 'run/_vars_/shuffle_indices')
                if saveloss:    loss_saver = save_process_info(hdf5_fname, 'run/_vars_/losses')
                if savecost:    cost_saver = save_process_info(hdf5_fname, 'run/_vars_/costs')

                if save_hdf5 or saveparam:  bestparam_saver = save_process_info(hdf5_fname, 'run/_vars_/best_parameters')
                if save_hdf5 or savegrad:   bestgrad_saver = save_process_info(hdf5_fname, 'run/_vars_/best_gradients')
                if save_hdf5 or saveparam:  lastparam_saver = save_process_info(hdf5_fname, 'run/_vars_/last_parameters')
                if save_hdf5 or savegrad:   lastgrad_saver = save_process_info(hdf5_fname, 'run/_vars_/last_gradients')


            # 1.3. INITIALIZE AND RUN LOOP
                if saveparam: param_saver(str(0), self.param_init.reshape(1,-1))
            
            #params = jnp.array(self.param_init)
            seqcs_xin_tr = jnp.array(seqcs_xin_tr)
            seqcs_y_tr = jnp.array(seqcs_y_tr)

            best_Eval = jnp.inf

            epoch_in_loop = 0 # counting epochs in current run

            while self.current_epoch < self.epochs and self.plateau < self.early_stop:
                self.current_epoch += 1; self.plateau += 1
                epoch_in_loop += 1

                if verbose and jax.process_index() == 0:
                    logger.info(' Starting epoch %i/%i' %(self.current_epoch, self.epochs))

                if self.shuffle:
                    if loadshuffle is None:
                        self.shuf_key, subkey = jax.random.split(self.shuf_key)
                        indices = jax.random.permutation(subkey,Ntr)
                    if loadshuffle is not None:
                        indices = loadshuffle[self.current_epoch]
                    if saveshuffle:
                        shuffle_saver(str(self.current_epoch), np.array(indices))
                else:
                    indices = jnp.arange(Ntr)

                batch_indices = [indices[i*self.batch_size:(i+1)*self.batch_size] for i in range(nbatches-1)] + [indices[(nbatches-1)*self.batch_size:]] # second term generates a batch with the last samples

                X_shuffled = seqcs_xin_tr[indices]
                y_shuffled = seqcs_y_tr[indices]

                grad_list = []
                param_list = []
                gradN_list = []
                loss_list = []

                # 1.3.1. Run inner loop over mini batches
                for ib,batch in enumerate(batch_indices):

                    if verbose>1 and jax.process_index() == 0:
                        logger.info(f"  Processing batch {ib+1}/{len(batch_indices)}")

                    if self.grad == 'autodiff':
                        self.opt_state, self.params, gradient  = self.update_params(self.opt_state, self.params, X_shuffled[batch], y_shuffled[batch])
                    # elif self.grad == 'fd':
                    #     gradient = self.loss_grad_fd()
                    # else:
                    #     gradient = self.loss_grad_psr()
                    
                    # TODO:
                    # if compute_phys_info:
                    #     pass # TO DO: compute and save physical info during training
                    #     # For accomplishing this, the network must have a method to compute physical info given parameters and input samples

                    if savegrad==2: grad_list.append(list(gradient))
                    if saveparam==2: param_list.append(list(self.params))
                    if savegradN==2: gradN_list.append(jnp.linalg.norm(gradient))
                    if saveloss:
                        loss_thisbatch = self.loss_batch_compiled(self.params, X_shuffled[batch], y_shuffled[batch], self.wout, shots=self.shots)
                        loss_list.append(float(loss_thisbatch))
                
                
                # 1.3.2. Save intermediate training information
                if savegrad==1: grad_list = gradient
                if saveparam==1: param_list = self.params
                if savegradN==1: gradN_list = jnp.linalg.norm(gradient)
                
                if savegrad and jax.process_index() == 0:
                    grad_saver(str(self.current_epoch), jnp.array(grad_list))
                    if verbose: logger.info(" Gradient saved in %s" %hdf5_fname)
                if saveparam and jax.process_index() == 0:
                    param_saver(str(self.current_epoch), jnp.array(param_list))
                    if verbose: logger.info(" Parameter set saved in %s" %hdf5_fname)
                if savegradN and jax.process_index() == 0:
                    gradN_saver(str(self.current_epoch), jnp.array(gradN_list))
                    if verbose: logger.info(" Gradient norm saved in %s" %hdf5_fname)
                if saveloss and jax.process_index() == 0:
                    loss_saver(str(self.current_epoch), jnp.array(loss_list))
                    if verbose: logger.info(" Loss saved in %s" %hdf5_fname)

                Etr  = self.compute_cost(self.params, seqcs_xin_tr, seqcs_y_tr, self.wout)
                Eval = self.compute_cost(self.params, seqcs_xin_val, seqcs_y_val, self.wout)

                if savecost and jax.process_index() == 0:
                    cost_saver(str(self.current_epoch), np.array([Etr, Eval]))
                    if verbose: logger.info(" Cost saved in %s" %hdf5_fname)

                if verbose and jax.process_index() == 0: logger.info(' ==> Cost (RMSE)    %4i  %10.6f %10.6f' %(self.current_epoch, Etr, Eval))

                # 1.3.3. Proclaim current epoch as solution
                if Eval < best_Eval:
                    self.plateau = 0

                    best_Eval = Eval
                    if self.grad == 'autodiff':
                        best_gradient = self.autograd(self.params, X_shuffled[batch], y_shuffled[batch])
                    # elif self.grad == 'fd':
                    #     best_gradient = self.loss_grad_fd(params, X_shuffled[batch], y_shuffled[batch], self.wout, eps=self.eps)
                    # else:
                    #     best_gradient = self.loss_grad_psr()
                    best_params = self.params
                    if (save_hdf5 or saveparam) and jax.process_index() == 0:
                        bestparam_saver('params', best_params); bestparam_saver('epoch', self.current_epoch)
                        if verbose: logger.info(" Best parameters saved in %s" %hdf5_fname)
                    if savegrad and jax.process_index() == 0:
                        bestgrad_saver('grad', best_gradient); bestgrad_saver('epoch', self.current_epoch)
                        if verbose: logger.info(" Best gradient saved in %s" %hdf5_fname)
                
                # 1.3.4. Save checkpoint for recovering in case of failure
                if self.current_epoch%checkpoint == 0 and jax.process_index() == 0:
                    print('saving checkpoint')
                    ckptime = time.time_ns()
                    if save_hdf5:
                        save_dict_to_h5(hdf5_fname, {f'run/_vars_/checkpoint_time/{self.current_epoch}': ckptime})
                        
                    self.save_ckp(objfname+'-ckp', self.current_epoch)
                    if verbose and jax.process_index() == 0: logger.info(' Checkpoint saved at epoch %i' %self.current_epoch)

            
            if verbose and epoch_in_loop==0:
                logger.info(" Starting epoch >= epochs and no training was done.")
               
            # 1.4. SAVE LAST PARAMETERS AND GRADIENTS
            if self.grad == 'autodiff' and epoch_in_loop>0:
                last_gradient = self.autograd(self.params, X_shuffled[batch], y_shuffled[batch])
            # elif self.grad == 'fd':
            #     best_gradient = self.loss_grad_fd(params, X_shuffled[batch], y_shuffled[batch], self.wout, eps=self.eps)
            # else:
            #     best_gradient = self.loss_grad_psr()
            last_params = self.params

            if (save_hdf5 or saveparam) and jax.process_index() == 0:
                lastparam_saver('params', last_params); lastparam_saver('epoch', self.current_epoch)
            if savegrad and epoch_in_loop>0 and jax.process_index() == 0:
                lastgrad_saver('grad', last_gradient)
                lastgrad_saver('epoch', self.current_epoch)
                if verbose: logger.info("Last parameters and gradient saved in %s" %hdf5_fname)

            # 1.5. SAVE FINAL TIME AND INCREASE THE RUN COUNTER
            
            train_fintime = time.time_ns()
            if save_hdf5 and jax.process_index() == 0: save_dict_to_h5(hdf5_fname, {'run/_vars_/final_time': train_fintime})

            self.run_counter += 1

            return last_params # TODO: return object with more information
        

        except Exception as e:
            error_type = type(e).__name__
            if verbose: logger.error(f"{error_type}: {e}")
            traceback.print_exc(file=sys.stderr) #print

        

    def tree_flatten(self):
        children = (self.run_counter,
                    self.main_key,
                    self.shuf_key,
                    self.opt_state,
                    self.current_epoch,
                    self.params,
                    )
        aux_data = dict(network=self.network,
                        lossf=self.lossf,
                        wout=self.wout,
                        datfile=self.datfile,
                        partitions=self.partitions,
                        ddist_seed=self.ddist_seed,
                        norm_factor=self.norm_factor,
                        normalize=self.normalize,
                        modelID=self.modelID,
                        origID=self.origID,
                        main_seed=self.main_seed,
                        optimizer_name=self.optimizer_name,
                        optimizer_args=self.optimizer_args,
                        param_init=self.param_init,
                        epochs=self.epochs,
                        grad=self.grad,
                        shuffle=self.shuffle,
                        costf=self.costf,
                        shuf_seed=self.shuf_seed,
                        batch_size=self.batch_size,
                        early_stop=self.early_stop,
                        shots=self.shots,
                        eps=self.eps,
                        info=self.info, #notarg
                        train_samples=self.train_samples, #notarg
                        val_samples=self.val_samples, #notarg
                        test_samples=self.test_samples, #notarg
                        )
        return (children,aux_data)
    


    @classmethod
    def tree_unflatten(cls,aux_data,children):
        run_counter,main_key,shuf_key,opt_state,current_epoch,params = children
        init_args = ['network', 'lossf', 'wout', 'datfile', 'partitions', 'ddist_seed', 'norm_factor', 'normalize',
                     'modelID', 'origID', 'main_seed', 'optimizer_name', 'optimizer_args', 'param_init', 'epochs', 'grad',
                     'shuffle', 'costf', 'shuf_seed', 'batch_size', 'early_stop', 'shots', 'eps']
        init_dict = {k:aux_data[k] for k in init_args}
        obj=cls(**init_dict)
        obj.run_counter=run_counter
        obj.main_key=main_key
        obj.shuf_key=shuf_key
        obj.params = params
        obj.info = aux_data.get('info')
        obj.train_samples = aux_data.get('train_samples')
        obj.val_samples = aux_data.get('val_samples')
        obj.test_samples = aux_data.get('test_samples')
        obj.opt_state = opt_state
        obj.current_epoch = current_epoch
        return obj
    
#TODO: recuperador de run.




@register_pytree_node_class
class Model(Trainer):
    pass


#     def __init__(self, trainrunID:Union[str,None]=None,
#                 testID:Union[str,None]=None,
#                 select_param:str = 'best',
#                 path:str='',
#                 **kwargs,
#                 ):
#         """ Testing class.
#             It can load a training instance from file or create a new testing one from parameters.
#         Args:
#             trainrunID (Union[str,None], optional): Identifier of the training instance to be loaded. If None, a new instance is created from parameters. Defaults to None.
#             testID (Union[str,None], optional): Identifier for the testing instance. If None, the current time in nanoseconds is used. Defaults to None.
#             select_param (str, optional): Selects which set of parameters to load from the training instance. 
#                                           'best' loads the parameters that achieved the best validation score during training.
#                                           'last' loads the parameters at the end of training. Defaults to 'best'.
#             path (str, optional): Path to load the training files. Defaults to ''.
#             **kwargs: Additional parameters to create a new testing instance if trainrunID is None.
#         """
        
#         instance_time = time.time_ns()

#         if trainrunID is not None:
#             try:
#                 with open(path + 'tra' + trainrunID + '.pkl', 'rb') as f:
#                     loaded_training = pickle.load(f)
#                 self.__dict__.update(loaded_training.__dict__)
#                 self.__dict__.update(kwargs)

#             except Exception as e:
#                 print('Exception ', e)
#                 print('Retry by hand')

#             self.h5file = path + 'tra' + trainrunID + '.hdf5'


#             with h5py.File(path + 'tra' + trainrunID + '.hdf5', 'r') as f:
#                 if select_param == 'best':
#                     self.sol_params = f['best_parameters']['params'][()]
#                 elif select_param == 'last':
#                     self.sol_params = f['last_parameters']['params'][()]
#                 else:
#                     raise ValueError("select_param must be 'best' or 'last'.")

                

#         else:
#             self.model = kwargs.get('model')
#             self.wout = kwargs.get('wout'); self.Nwout = len(self.wout)
#             self.datfile = kwargs.get('datfile')
#             partitions = kwargs.get('partitions', (0.6, 0.2, 0.2))
#             self.train_samples, self.val_samples, self.test_samples = partitions
#             assert self.train_samples + self.val_samples +self.test_samples <= 1.0, "train_samples and val_samples must sum to less than 1.0"
#             self.ddist_seed = kwargs.get('ddist_seed')
#             self.norm_factor = kwargs.get('norm_factor', np.pi/2.)
#             self.normalize = kwargs.get('normalize', True)
#             rng = kwargs.get('rng')
#             if rng is not np.random.Generator:
#                 self.rng = np.random.default_rng(rng)
#             else:
#                 self.rng = rng
#             self.batch_size = kwargs.get('batch_size')
#             self.costf = kwargs.get('costf')

#             self.sol_params = kwargs.get('sol_params')
        

#         if testID is None:
#             self.testID = str(instance_time)
#         else:
#             self.testID = testID
        
        


    @partial(jax.jit, static_argnums=(0))
    def predict_on_batch(self, params, xin, wout, shots:Union[int,None]=None):
        """ Method to predict a batch of samples. Includes training, validation and test sets.
            Test set also includes sliding windows to cover all the points (timesteps).

        Args:
            shots (int, optional): Number of shots for simulated sampling noise. Defaults to None.
                                   If None, the number is defined in the constructor; else, the argument value is considered.

        Returns:
            jax.numpy.array: Output data.
        """

        yb = jax.vmap(self.network.__call__, in_axes=(None,0,None))(params,xin,shots)[:,wout]

        return yb



    def predict(self, trainedID, path='', shots:Union[int,None]=None, select_param='best'):
        """ Method to predict FULL dataset. Includes training, validation and test sets.
            Test set also includes sliding windows to cover all the points (timesteps).

        Args:
            shots (int, optional): Number of shots for simulated sampling noise. Defaults to None.
                                   If None, the number is defined in the constructor; else, the argument value is considered.

        Returns:
            tuple: jax.numpy.array's of Output data. 
                   TRAIN:       times_x_tr, times_y_tr, seqcs_xin_tr, seqcs_y_tr, yb_tr,
                   VALIDATION:  times_x_val, times_y_val, seqcs_xin_val, seqcs_y_val, yb_val, 
                   TEST:        times_x_tst, times_y_tst, seqcs_xin_tst, seqcs_y_tst, yb_tst,
                   SLIDED TEST: times_x_slided, times_y_slided, seqcs_xin_slided, seqcs_y_slided, yb_slided
        """

        #try:
        if jax.process_index() == 0:
            with h5py.File(path+'tra'+trainedID+'.hdf5') as f:
                tr_samples = f['run/_vars_/tr_samples'][()]
                val_samples = f['run/_vars_/val_samples'][()]
                trval_choice=[tr_samples,val_samples]
                if select_param=='last':
                    params = f['run/_vars_/last_parameters']['params'][()]
                else:
                    params = f['run/_vars_/best_parameters']['params'][()]
        # except Exception as e:
        #     print(e)
        #     print('Generating tr_samples and val_samples with random number.')
        #     trval_choice=None
        
        if jax.process_index() == 0:
            _, (times_x_tr, times_y_tr, seqcs_xin_tr, seqcs_y_tr,  times_x_val, times_y_val, seqcs_xin_val, seqcs_y_val) = \
            prepare_data(self.datfile, self.network, self.wout, partitions=(self.train_samples,self.val_samples,self.test_samples), trval_choice=trval_choice, norm_factor=self.norm_factor, normalize=self.normalize) # (1/12) encontrado BUG: normalize no estaba indicado en v0.3.0

            _, (times_x_tst, times_y_tst, seqcs_xin_tst, seqcs_y_tst,  times_x_slided, times_y_slided, seqcs_xin_slided, seqcs_y_slided) = \
            prepare_testdata(self.datfile, self.network, self.wout, partitions=(self.train_samples,self.val_samples,self.test_samples), norm_factor=self.norm_factor, normalize=self.normalize) # (1/12) encontrado BUG: normalize no estaba indicado en v0.3.0

        yb_tr       = self.predict_on_batch(params,seqcs_xin_tr,self.wout, shots)
        yb_val      = self.predict_on_batch(params,seqcs_xin_val,self.wout, shots)
        yb_tst      = self.predict_on_batch(params,seqcs_xin_tst,self.wout, shots)
        yb_slided   = self.predict_on_batch(params,seqcs_xin_slided,self.wout, shots)

        return times_x_tr, times_y_tr, seqcs_xin_tr, seqcs_y_tr, yb_tr, times_x_val, times_y_val, seqcs_xin_val, seqcs_y_val, yb_val, times_x_tst, times_y_tst, seqcs_xin_tst, seqcs_y_tst, yb_tst, times_x_slided, times_y_slided, seqcs_xin_slided, seqcs_y_slided, yb_slided



    def evaluate(self, trainedID, path='', costfs=None, shots:Union[int,None]=None, select_param='best'):
        """ Method to compute scores on dataset.

        Args:
            data (tuple): Tuple like Output of predict_dataset method.

        Returns:
            dict: Scores on training, validation and test sets.
        """

        if costfs==None:
            costfs = [self.costf]
        elif not isinstance(costfs,list):
            costfs = [costfs]

        _, _, _, seqcs_y_tr, yb_tr, _, _, _, seqcs_y_val, yb_val, _, _, _, seqcs_y_tst, yb_tst, _, _, _, seqcs_y_slided, yb_slided = \
        self.predict(trainedID, path=path, shots=shots, select_param=select_param)

        scores = {}

        for costfun in costfs:
            Etr         = float(costfun(yb_tr[:,self.wout].flatten(), seqcs_y_tr.flatten()))
            Eval        = float(costfun(yb_val[:,self.wout].flatten(), seqcs_y_val.flatten()))
            Etst        = float(costfun(yb_tst[:,self.wout].flatten(), seqcs_y_tst.flatten()))
            Etst_slided = float(costfun(yb_slided[:,self.wout].flatten(), seqcs_y_slided.flatten()))

            scores |= {costfun.__class__.__name__: {'tr': Etr, 'val': Eval, 'tst': Etst, 'tst_slided': Etst_slided}}

        return scores
    

#    @classmethod
#def recover(cls, modelID, path=''):
def recover(origID, origpath='', newID=None, newpath=''):
    if newID == None:
        newID = origID+'r'
    
    if jax.process_index() == 0:
        h5dict = load_dict_from_h5(origpath+'tra'+origID+'.hdf5')

        encoder_class_ = h5dict['_args_']['network']['_args_']['encoder']['_class_']
        encoder_args_ = h5dict['_args_']['network']['_args_']['encoder']['_args_']
        encoder = getattr(qurecnets.unilayers, encoder_class_)(**encoder_args_) # This is equivalent to: encoder = qurecnets.unilayers.encoder_class_(**encoder_args_)
        
        evolver_class_ = h5dict['_args_']['network']['_args_']['evolver']['_class_']
        evolver_args_ = h5dict['_args_']['network']['_args_']['evolver']['_args_']
        evolver = getattr(qurecnets.unilayers, evolver_class_)(**evolver_args_)

        outlayer_class_ = h5dict['_args_']['network']['_args_']['outlayer']['_class_']
        outlayer_args_ = h5dict['_args_']['network']['_args_']['outlayer']['_args_']
        outlayer = getattr(qurecnets.outlayers, outlayer_class_)(**outlayer_args_)

        network_class_ = h5dict['_args_']['network']['_class_']
        network_args_ = h5dict['_args_']['network']['_args_']
        network_args_.pop('encoder',None); network_args_.pop('evolver',None); network_args_.pop('outlayer',None)
        network = getattr(qurecnets.networks, network_class_)(encoder=encoder,evolver=evolver,outlayer=outlayer,
                                                              **{key:value for (key,value) in network_args_.items()})
        
        lossf_class_ = h5dict['_args_']['lossf']['_class_']
        lossf_args_ = h5dict['_args_']['lossf']['_args_']
        lossf = getattr(qurecnets.lossfs,lossf_class_)(**lossf_args_)

        costf_class_ = h5dict['_args_']['costf']['_class_']
        costf_args_ = h5dict['_args_']['costf']['_args_']
        costf = getattr(qurecnets.lossfs,costf_class_)(**costf_args_)

        Model_class_ = h5dict['_class_']
        Model_args_ = h5dict['_args_']
        Model_args_.pop('network',None); Model_args_.pop('lossf',None); Model_args_.pop('costf',None); Model_args_.pop('modelID',None); Model_args_.pop('origID',None)
        template = getattr(qurecnets.modelling, Model_class_)(network=network, lossf=lossf, costf=costf, modelID=newID, origID=origID, **Model_args_)

        #using checkpoint modern version
        checkpointer = ocp.CheckpointManager(os.path.abspath(origpath+'tra'+origID+'-ckp'),item_names=('state',)) #, options=ocp.CheckpointManagerOptions(max_to_keep=1, create=True)
        latest_step = checkpointer.latest_step()
        model = checkpointer.restore(latest_step, args=ocp.args.Composite(state=ocp.args.StandardRestore(template)))['state']

    return model
    
    # except Exception as e:
    #     print(e)



def slide_window(nT:int,Nwout:int,times_x:np.ndarray,times_y:np.ndarray,seqcs_xin:np.ndarray,seqcs_y:np.ndarray):
    """ Function to generate a sliding window over test data.
    Args:
        nT (int): Number of time steps in the QRNN model.
        Nwout (int): Number of output time steps.
        times_x (numpy.ndarray): Input time sequences. Shape (nsamples,nT)
        times_y (numpy.ndarray): Target time sequences. Shape (nsamples,Nwout)
        seqcs_xin (numpy.ndarray): Input data sequences. Shape (nsamples,nT,nE)
        seqcs_y (numpy.ndarray): Target data sequences. Shape (nsamples,Nwout)
    Returns:
        tuple: Slided data sequences. Shape:
               times_x_slided: (nslided,nT)
               times_y_slided: (nslided,nT)
               seqcs_xin_slided: (nslided,nT,nE)
               seqcs_y_slided: (nslided,nT)
    """
    times_x_flat = times_x.flatten()
    times_y_flat = times_y.flatten()
    seqcs_xin_flat = seqcs_xin.reshape(-1, seqcs_xin.shape[-1])
    seqcs_y_flat = seqcs_y.flatten()

    nsamples = len(times_x_flat)//nT

    times_x_slided = jnp.array([])
    times_y_slided = jnp.array([])
    seqcs_xin_slided = jnp.array([[]])
    seqcs_y_slided = jnp.array([])

    new_Nwout = jnp.gcd(nT,Nwout)
    if new_Nwout != Nwout: print('[INFO] sliding_window adjusted Nwout from ', Nwout, ' to ', new_Nwout, ' because just GCD with nT=', nT, ' can fill all time steps.')
    for partition in range(nT//new_Nwout):
        times_x_slided = jnp.concatenate([times_x_slided, times_x_flat[partition*new_Nwout:-(nT-partition*new_Nwout)].reshape(nsamples,nT)])
        times_y_slided = jnp.concatenate([times_y_slided, times_y_flat[partition*new_Nwout:-(nT-partition*new_Nwout)].reshape(nsamples,nT)])
        seqcs_xin_slided = jnp.vstack([seqcs_xin_slided, seqcs_xin_flat[partition*new_Nwout:-(nT-partition*new_Nwout)].reshape(nsamples,nT, -1)])
        seqcs_y_slided = jnp.concatenate([seqcs_y_slided, seqcs_y_flat[partition*new_Nwout:-(nT-partition*new_Nwout)].reshape(nsamples,nT)])
    
    return times_x_slided, times_y_slided, seqcs_xin_slided, seqcs_y_slided

        
                





