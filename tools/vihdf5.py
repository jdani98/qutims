# -*- coding: utf-8 -*-

"""
 Title: TOOLS FOR COST CURVES.
 Description: .

Created 
@author: Gemini 3
"""

import h5py
import argparse
import sys
import numpy as np
import re

def to_root_notation(h5_path):
    if h5_path == "/":
        return "root"
    return h5_path

def from_dot_notation(dot_path, current_path):
    if not dot_path or dot_path == ".":
        return current_path
    if dot_path == "..":
        if current_path == "/": return "/"
        parts = current_path.strip("/").split("/")
        return "/" + "/".join(parts[:-1]) if len(parts) > 1 else "/"
    
    target = dot_path.replace(".", "/")
    if target.startswith("/"):
        return target
    
    return f"{current_path}/{target}".replace("//", "/")

def list_structure(obj, max_level, current_level=0):
    if current_level >= max_level:
        return
    if isinstance(obj, h5py.Group):
        for key in obj.keys():
            item = obj[key]
            indent = "  " * current_level
            # Removed icons, added simple text labels
            label = "(G)" if isinstance(item, h5py.Group) else "(D)"
            print(f"{indent}|- {key} {label}")
            list_structure(item, max_level, current_level + 1)

def parse_cat_argument(arg):
    """
    Parses 'dataset[0:10, :]' into ('dataset', '0:10, :')
    """
    match = re.match(r"([^\[]+)(?:\[(.*)\])?", arg)
    if match:
        return match.groups()
    return arg, None

def explore_hdf5(filename):
    try:
        with h5py.File(filename, 'r') as f:
            current_path = "/"
            print(f"\n--- HDF5 Explorer: {filename} ---")
            
            while True:
                try:
                    prompt_path = to_root_notation(current_path)
                    user_input = input(f"h5_explorer [{prompt_path}]> ").strip().split()
                    if not user_input: continue
                    
                    cmd = user_input[0].lower()
                    args = user_input[1:]

                    # --- Navigation ---
                    if cmd == 'cd':
                        target = args[0] if args else "/"
                        new_path = from_dot_notation(target, current_path)
                        if new_path in f and isinstance(f[new_path], h5py.Group):
                            current_path = new_path
                        else:
                            print(f"Error: '{target}' not found or is not a group.")

                    # --- Listing (Default depth 1, no icons) ---
                    elif cmd == 'ls':
                        depth = int(args[0]) if args else 1
                        list_structure(f[current_path], depth)

                    # --- Dataset Info ---
                    elif cmd == 'info':
                        if not args: continue
                        target = from_dot_notation(args[0], current_path)
                        if target in f:
                            obj = f[target]
                            print(f"\nMetadata for '{args[0]}':")
                            if isinstance(obj, h5py.Dataset):
                                print(f"  Shape:  {obj.shape}")
                                print(f"  Length: {len(obj) if obj.ndim > 0 else 'Scalar'}")
                                print(f"  Dtype:  {obj.dtype}")
                            if obj.attrs:
                                print("  Attributes:")
                                for k, v in obj.attrs.items():
                                    print(f"    - {k}: {v}")
                        else:
                            print(f"Error: '{args[0]}' not found.")

                    # --- Cat with Slicing Support ---
                    elif cmd == 'cat':
                        if not args: continue
                        name, slice_str = parse_cat_argument(args[0])
                        target = from_dot_notation(name, current_path)
                        
                        if target in f and isinstance(f[target], h5py.Dataset):
                            ds = f[target]
                            if slice_str:
                                # This evaluates the string as a numpy slice safely
                                try:
                                    # We use np.index_exp to handle the string slicing logic
                                    idx = eval(f"np.s_[{slice_str}]")
                                    print(ds[idx])
                                except Exception as e:
                                    print(f"Slicing Error: {e}")
                            else:
                                print(ds[()])
                        else:
                            print(f"Error: '{name}' is not a dataset.")

                    elif cmd in ['exit', 'quit']: break
                    elif cmd == 'help':
                        print("cd <path>      : Move groups (e.g., 'cd ..' or 'cd log.data')")
                        print("ls [n]         : List groups (G) and datasets (D) up to n levels")
                        print("info <name>    : Show shape, dtype, and metadata")
                        print("cat <name>[sl] : Show data. Supports slicing: 'cat my_ds[0:5, :]'")
                    else:
                        print(f"Unknown command: {cmd}")

                except EOFError: break
                except Exception as e: print(f"Error: {e}")

    except Exception as e:
        print(f"Could not open file: {e}")
    except KeyboardInterrupt:
        print("\nExiting...")


def main():
    parser = argparse.ArgumentParser(description="Interactive HDF5 Explorer")
    parser.add_argument("filename", help="The HDF5 file to open.")
    args = parser.parse_args()
    explore_hdf5(args.filename)