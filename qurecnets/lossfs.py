# -*- coding: utf-8 -*-

"""
 Title: LOSS FunctionS.
 Description: This module contains the class to compute MSE loss function and its derivative.

Created (current version) 23/01/2026
@author: jdviqueira

Copyright 2026 José Daniel Viqueira
"""

import jax
import jax.numpy as jnp
from jax.tree_util import register_pytree_node_class
from typing import Union



class lossfun:
    def __init__(self):
        self.info = {}


@register_pytree_node_class
class mse(lossfun):
    """Class for Mean Squared Error Loss function.
    """

    def __init__(self):
        super().__init__()

        ARGS = dict(locals())
        ARGS.pop('self', None)
        ARGS.pop('__class__', None)

        self.info |= {'_class_': self.__class__.__name__, '_args_': ARGS}



    def __call__(self, yb:jnp.ndarray,y:jnp.ndarray,wout:Union[jnp.ndarray,list,None]=None):
        """Loss function. Mean Squared Error of prediction and targets.

        Args:
            yb (jax.numpy.array): Output series evaluated from QRNN. shape (nT,)
            y (jax.numpy.array): Target series. shape (nT,)
            wout (Union[jax.numpy.ndarray,list,None]): List of points to predict. Loss is computed with yb[-Nwout:]-y[-Nwout:]. Default: all points.

        Returns:
            float: MSE Loss function
        """

        if wout is None:
            wout_arr = jnp.arange(len(y), dtype=int)
        if isinstance(wout,list):
            wout_arr = jnp.array(wout, dtype=int)

        Nwout = len(wout_arr)
        diff = yb[wout_arr] - y[wout_arr]
        return (1./Nwout)*jnp.sum(jnp.square(diff))
    

    def tree_flatten(self):
        children = ()
        aux_data = ()
        return (children,aux_data)
    
    @classmethod
    def tree_unflatten(cls,aux_data,children):
        return cls()
    


    #deprecated:
    # def loss_deriv(self, yb:np.ndarray,y:np.ndarray,partials:np.ndarray,wout:Union[list,None]=None):
    #     """Loss function derivative. Mean Squared Error of prediction and targets.

    #     Args:
    #         yb (numpy.array): Output series evaluated from QRNN. shape (nT,)
    #         y (numpy.array): Target series. shape (nT,)
    #         partials (numpy.array): Series of partial derivatives of expectation values every time step.
    #         wout (Union[list,None]): List of points to predict. Loss derivative is computed with yb[-Nwout:]-y[-Nwout:]. Default: all points.

    #     Returns:
    #         float: MSE Loss function derivative
    #     """
    #     if wout is None:
    #         wout = list(range(len(y)))
    #     Nwout = len(wout)
    #     return (1./Nwout)*np.sum(2.*(yb-y)[wout]*partials[wout])




@register_pytree_node_class
class rmse(lossfun):
    """Class for Root Mean Squared Error Loss function.
    """

    def __init__(self):
        super().__init__()

        ARGS = dict(locals())
        ARGS.pop('self', None)
        ARGS.pop('__class__', None)

        self.info |= {'_class_': self.__class__.__name__, '_args_': ARGS}
    


    def __call__(self, yb:jnp.ndarray,y:jnp.ndarray,wout:Union[jnp.ndarray,list,None]=None):
        """Loss function. Mean Squared Error of prediction and targets.

        Args:
            yb (jax.numpy.ndarray): Output series evaluated from QRNN. shape (nT,)
            y (jax.numpy.ndarray): Target series. shape (nT,)
            wout (Union[jax.numpy.ndarray,list,None]): List of points to predict. Loss is computed with yb[-Nwout:]-y[-Nwout:]. Default: all points.

        Returns:
            float: MSE Loss function
        """

        #TODO: assertion error si las longitudes no coinciden porque la expresión del return "traga" con logitudes diferentes
        if wout is None:
            wout_arr = jnp.arange(len(y), dtype=int)
        if isinstance(wout,list):
            wout_arr = jnp.array(wout, dtype=int)

        Nwout = len(wout_arr)
        diff = yb[wout_arr] - y[wout_arr]

        return jnp.sqrt((1./Nwout)*jnp.sum(jnp.square(diff)))


    def tree_flatten(self):
        children = ()
        aux_data = ()
        return (children,aux_data)
    
    @classmethod
    def tree_unflatten(cls,aux_data,children):
        return cls()


    #deprecated:
    # def loss_deriv(self, yb:np.ndarray,y:np.ndarray,partials:np.ndarray,wout:Union[list,None]=None):
    #     """Loss function derivative. Mean Squared Error of prediction and targets.

    #     Args:
    #         yb (numpy.array): Output series evaluated from QRNN. shape (nT,)
    #         y (numpy.array): Target series. shape (nT,)
    #         partials (numpy.array): Series of partial derivatives of expectation values every time step.
    #         wout (Union[list,None]): List of points to predict. Loss derivative is computed with yb[-Nwout:]-y[-Nwout:]. Default: all points.

    #     Returns:
    #         float: MSE Loss function derivative
    #     """
    #     if wout is None:
    #         wout = list(range(len(y)))
    #     Nwout = len(wout)
    #     return (1./Nwout)*np.sum(2.*(yb-y)[wout]*partials[wout])/(2.*self.__call__(yb,y,wout))


class PearsonsCorrelation(lossfun):
    """Class for Pearson's Correlation Coefficient Loss function.
    """
    def __call__(self, yb:jnp.ndarray,y:jnp.ndarray,wout:Union[jnp.ndarray,list,None]=None):
        """Loss function. Pearson's Correlation Coefficient of prediction and targets.

        Args:
            yb (jax.numpy.array): Output series evaluated from QRNN. shape (nT,)
            y (jax.numpy.array): Target series. shape (nT,)
            wout (Union[jax.numpy.array,list,None]): List of points to predict. Loss is computed with yb[-Nwout:]-y[-Nwout:]. Default: all points.

        Returns:
            float: MSE Loss function
        """
        if wout is None:
            wout_arr = jnp.arange(len(y), dtype=int)
        if isinstance(wout,list):
            wout_arr = jnp.array(wout, dtype=int)

        Nwout = len(wout_arr)
        ybm = jnp.mean(yb[wout_arr])
        ym = jnp.mean(y[wout_arr])

        return ((yb-ybm)@(y-ym))/jnp.sqrt(((yb-ybm)@(yb-ybm))*((y-ym)@(y-ym)))

#     #TODO: Pearson correlation coefficient's derivative
#     def loss_deriv(self, yb:np.ndarray,y:np.ndarray,partials:np.ndarray,wout:Union[list,None]=None):
#         """Loss function derivative. Mean Squared Error of prediction and targets.

#         Args:
#             yb (numpy.array): Output series evaluated from QRNN. shape (nT,)
#             y (numpy.array): Target series. shape (nT,)
#             partials (numpy.array): Series of partial derivatives of expectation values every time step.
#             wout (Union[list,None]): List of points to predict. Loss derivative is computed with yb[-Nwout:]-y[-Nwout:]. Default: all points.

#         Returns:
#             float: MSE Loss function derivative
#         """
#         if wout is None:
#             wout = list(range(len(y)))
#         Nwout = len(wout)
#         return 1.




class capacity(lossfun):
    """Class for Capacity Loss function. It is defined as the square of Pearson's correlation coefficient.
    """
    def __call__(self, yb:jnp.ndarray,y:jnp.ndarray,wout:Union[jnp.ndarray,list,None]=None):
        """Loss function. Capacity of prediction and targets.

        Args:
            yb (jax.numpy.ndarray): Output series evaluated from QRNN. shape (nT,)
            y (jax.numpy.ndarray): Target series. shape (nT,)
            wout (Union[jax.numpy.ndarray,list,None]): List of points to predict. Loss is computed with yb[-Nwout:]-y[-Nwout:]. Default: all points.

        Returns:
            float: MSE Loss function
        """
        if wout is None:
            wout_arr = jnp.arange(len(y), dtype=int)
        if isinstance(wout,list):
            wout_arr = jnp.array(wout, dtype=int)

        ybm = jnp.mean(yb[wout_arr])
        ym = jnp.mean(y[wout_arr])

        return ((yb-ybm)@(y-ym))**2/(((yb-ybm)@(yb-ybm))*((y-ym)@(y-ym)))

#     #TODO: Pearson correlation coefficient's derivative
#     def loss_deriv(self, yb:np.ndarray,y:np.ndarray,partials:np.ndarray,wout:Union[list,None]=None):
#         """Loss function derivative. Capacity of prediction and targets.

#         Args:
#             yb (numpy.array): Output series evaluated from QRNN. shape (nT,)
#             y (numpy.array): Target series. shape (nT,)
#             partials (numpy.array): Series of partial derivatives of expectation values every time step.
#             wout (Union[list,None]): List of points to predict. Loss derivative is computed with yb[-Nwout:]-y[-Nwout:]. Default: all points.

#         Returns:
#             float: MSE Loss function derivative
#         """
#         if wout is None:
#             wout = list(range(len(y)))
#         Nwout = len(wout)
#         return 1.



@register_pytree_node_class
class BinaryCrossEntropy(lossfun):
    """Class for (mean) Binary Cross Entropy Loss function.
    """

    def __init__(self):
        super().__init__()

        ARGS = dict(locals())
        ARGS.pop('self', None)
        ARGS.pop('__class__', None)

        self.info |= {'_class_': self.__class__.__name__, '_args_': ARGS}
    


    def __call__(self, yb:jnp.ndarray,y:jnp.ndarray,wout:Union[jnp.ndarray,list,None]=None):
        """Loss function. Binary Cross Entropy of prediction and targets. When they are series (i.e., nT>1), it is the average of
        binary cross entropy evaluated on every single point.

        Args:
            yb (jax.numpy.ndarray): Output series evaluated from QRNN. shape (nT,)
            y (jax.numpy.ndarray): Target series. shape (nT,)
            wout (Union[jax.numpy.ndarray,list,None]): List of points to predict. Loss is computed with yb[-Nwout:]-y[-Nwout:]. Default: all points.

        Returns:
            float: Binary Cross Entropy Loss function
        """

        assert len(yb)==len(y), "Length of yb and y are different"
        if wout is None:
            wout_arr = jnp.arange(len(y), dtype=int)
        if isinstance(wout,list):
            wout_arr = jnp.array(wout, dtype=int)

        Nwout = len(wout_arr)
        y = jnp.array(y, dtype=int)

        def bce(prob,tar):
            epsilon = 1.e-7
            prob = jnp.clip(prob, epsilon, 1.0-epsilon)
            loss = (tar * jnp.log(prob) + (1 - tar) * jnp.log(1 - prob))
            return loss

        bce_msamp = jax.vmap(bce)(yb[wout_arr],y[wout_arr])

        return -(1./Nwout)*jnp.sum(bce_msamp)



    def tree_flatten(self):
        children = ()
        aux_data = ()
        return (children,aux_data)
    
    @classmethod
    def tree_unflatten(cls,aux_data,children):
        return cls()