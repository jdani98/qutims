# -*- coding: utf-8 -*-

"""
 Title: Physical magnitudes to monitor the model.
 Description: This module contains the parent class magnitude, and classes for evaluating magnitudes at monitorization.

Created (current version) 23/12/2025
@author: jdviqueira

Copyright 2026 José Daniel Viqueira
This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or any later version.
"""

import numpy as np
import scipy

from typing import Union
import copy


class magnitude:
    def __init__(self,precision=1e-7):
        self.precision=precision


class purity(magnitude):
    def __call__(self,rho):
        result = np.trace(rho@rho)
        assert result.imag < 1.e-7
        return result.real
    
    def minimal(self,n):
        return 1./2**n

class entropyVN(magnitude):
    def __call__(self,rho):
        result = -np.trace(rho@scipy.linalg.logm(rho))
        assert result.imag < 1.e-7
        return result.real