# -*- coding: utf-8 -*-

"""
 Title: UTILS.
 Description: Contains the definition of class emcParameters.

Created (current version) 08/08/2025
@author: jdviqueira

Copyright 2026 José Daniel Viqueira
This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or any later version.
"""

import numpy as np
import jax.numpy as jnp

from typing import Union
import os
import h5py

from datetime import datetime



def get_unique_filename(filename):
    """
    Generates a unique filename by adding a numeric suffix if a file
    with the same name already exists.

    Args:
        filename (str): The desired filename (e.g., 'report.txt').

    Returns:
        str: A unique filename that does not currently exist.
    """

    name, ext = os.path.splitext(filename)
    
    if not os.path.exists(filename):
        return filename
    
    counter = 1
    while True:
        new_filename = f"{name}_{counter}{ext}"
        if not os.path.exists(new_filename):
            return new_filename
        counter += 1
    


def get_unique_filenames(filenames):
    """
    Generates a unique common identifier by adding a numeric suffix if any file
    with the same name already exists.

    Args:
        filename (list): The desired filenames list.

    Returns:
        str: A unique filename that does not currently exist.
    """
    
    if not any(os.path.exists(filename) for filename in filenames):
        return filenames
    
    counter = 1
    while True:
        new_filenames = []
        for filename in filenames:
            name, ext = os.path.splitext(filename)
            new_filenames += [f"{name}_{counter}{ext}"]
        if not any(os.path.exists(filename) for filename in new_filenames):
            return new_filenames
        counter += 1




def save_dict_to_h5(file_path, data_dict):
    """Saves a nested dictionary to an HDF5 file using recursion.
    Args:
        file_path (str): Filename (and path) where to save the dictionary.
        data_dict (dict): Data to save in dictionary format.
    """
    with h5py.File(file_path, 'a') as f:
        _save_recursive(f, data_dict)




def _save_recursive(group, data_dict):
    """Helper function to recursively save dictionary items.
    Args:
        group (h5py.group): HDF5 group name.
        data_dict (dict): Data dictionary.
    """
    
    for key, value in data_dict.items():
        if isinstance(value, dict):
            sub_group = group.create_group(key)
            _save_recursive(sub_group, value)
        elif isinstance(value, (list, np.ndarray, jnp.ndarray, int, float, str,tuple)):
            if isinstance(value, list):
                value = np.array(value)
            if isinstance(value, str):
                dt = h5py.string_dtype(encoding='utf-8')
                group.create_dataset(key, data=value, dtype=dt)
            elif isinstance(value,tuple):
                group.create_dataset(key, data=np.array([float(x) if x is not None else np.nan for x in value]))
            elif isinstance(value, int) and value > 9223372036854775807:
                group.create_dataset(key, data=str(value))
            else:
                group.create_dataset(key, data=value)
        else:
            group.create_dataset(key, data=str(value.__class__))




def load_dict_from_h5(file_path):
    """Loads a dictionary from an HDF5 file using recursion.
    Args:
        file_path (str): Filename (and path) to read.
    Return:
        dict: All the data in h5 file as a dictionary.
        """
    with h5py.File(file_path, 'r') as f:
        return _load_recursive(f)




def _load_recursive(group):
    """Helper function to recursively load dictionary items.
    Args:
        (h5py.group): Group read form hd5f file.
    Return:
        dict: Data as dictionary.
    """
    data_dict = {}
    for key, item in group.items():
        if isinstance(item, h5py.Group):
            data_dict[key] = _load_recursive(item)
        elif isinstance(item, h5py.Dataset):
            value = item[()]
            if isinstance(value, bytes):
                value = value.decode('utf-8')
            elif isinstance(value, np.ndarray) and value.dtype.kind == 'S':
                value = value.astype(str)
            data_dict[key] = value
    return data_dict




def print_h5_tree(file_path):
    """Prints the hierarchical structure of an HDF5 file with detailed dataset info.
    Args:
        file_path (str): Filename (and path) to print.
    """
    try:
        with h5py.File(file_path, 'r') as f:
            print(f"--- HDF5 File Tree: {file_path} ---")
            _print_recursive(f, 0)
    except IOError:
        print(f"Error: File not found at {file_path}")




def _print_recursive(group, indent_level):
    """Helper function to recursively print group and dataset names.
    Args:
        group (h5py.group): HDF5 Group.
        indent_level (int): Level in the hierarchy, being 0 the main level.
    """
    indent = "   " * indent_level
    for key, item in group.items():
        if isinstance(item, h5py.Group):
            print(f"{indent}└──■ {key}")
            _print_recursive(item, indent_level + 1)
        elif isinstance(item, h5py.Dataset):
            try:
                data = item[()]
            except (ValueError, TypeError):
                print(f"{indent}└──• {key}: [Data not readable]")
                continue
            
            # Case 1: The dataset is a single scalar value (int, float, string)
            if np.isscalar(data):
                if isinstance(data, (np.bytes_, bytes)):
                    data_info = data.decode('utf-8')
                else:
                    data_info = data
                print(f"{indent}└──• {key}: {data_info}")
            
            # Case 2: The dataset is a NumPy array or list (shape matters)
            elif isinstance(data, np.ndarray):
                print(f"{indent}└──• {key}: shape= {item.shape}, type= {item.dtype}")

            # Case 3: Other types of objects
            else:
                print(f"{indent}└──• {key}: object= {item},type= {type(data)}")




class save_process_info:
    def __init__(self, file_path, group_name):
        """
        Initializes the HDF5 file and creates a group for storing iteration data.
        It creates a file if it does not exist already.
        
        Args:
            file_path (str): Path to the HDF5 file.
            group_name (str): Name of the group to store iteration data.
        """
        self.file_path = file_path
        self.group_name = group_name

        with h5py.File(self.file_path, 'a') as f:
            if self.group_name not in f:
                f.create_group(self.group_name)

    
    def __call__(self, dataset, data):
        """
        Saves data for a specific iteration number.
        
        Args:
            dataset (str): The name of the dataset in the group.
            data (np.ndarray): The data to save.
        """

        try:
            with h5py.File(self.file_path, 'a') as f:
                iteration_group = f[self.group_name]

                if str(dataset) in iteration_group:
                    del iteration_group[str(dataset)]  # Delete existing dataset to overwrite
                
                if isinstance(data, list):
                    data = np.array(data)

                if isinstance(data, str):
                    dt = h5py.string_dtype(encoding='utf-8')
                    iteration_group.create_dataset(str(dataset), data=data, dtype=dt)
                elif isinstance(data, int) and data > 9223372036854775807:
                    iteration_group.create_dataset(str(dataset), data=str(data))
                elif not isinstance(data, dict):
                    iteration_group.create_dataset(str(dataset), data=data)
                else:
                    iteration_group.create_group(str(dataset))
                    _save_recursive(iteration_group[str(dataset)], data)
            
        except Exception as e:
            print(f"Error saving data for dataset '{dataset}': {e}")