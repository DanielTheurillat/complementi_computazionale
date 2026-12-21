import numpy as np
import matplotlib.pyplot as plt
from numba import jit, prange, objmode, set_num_threads
from datetime import datetime

from loop_funcs import *

# Flag per non far andare il pc in sleep
import ctypes
import sys
ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
import os
NUM_CORES = min((os.cpu_count() or 3)-2,24)
set_num_threads(NUM_CORES)

array_1d_int64 = np.ndarray[tuple[int],np.dtype[np.int64]]


RNG = np.random.default_rng()

@jit(parallel=True)
def _run_all(L:array_1d_int64, T:list[array_1d_float64], 
             samples:int, rng_seed:int, bw_termal:int = 100, 
             in_termal:int = 10_000, J:float=1., 
             len_samp:int = 1, sep:int = 3,
             ) -> array_3d_float64:
    
    num_L = L.size
    T_len = len(T)
    t_offsets = np.zeros(T_len + 1, dtype=np.int64)
    for i in range(T_len):
        t_offsets[i + 1] = t_offsets[i] + T[i].size

    out = np.zeros((num_L, t_offsets[T_len], 8), dtype=np.float64)

    for i in prange(T_len):
        rng = np.random.default_rng(rng_seed+i)
        start = t_offsets[i]
        end = t_offsets[i + 1]

        for j in range(num_L):
            l = L[j]
            if T[i][0] < 1.:
                out[j, start:end, :-1] = sweep_temp(l, T[i], samples, 
                    rng, J, 'cold', bw_termal, len_samp, sep, in_termal)
            else:
                out[j, start:end, :-1] = sweep_temp(l, T[i][::-1], 
                    samples, rng, J, 'hot', bw_termal, len_samp, sep, in_termal)
            out[j, start:end, -1] = l
    return out


def save_run_all(save_path:str, L:array_1d_int64, T:array_1d_float64, 
                 samples:int, seed:int|None = None, **kw_sim) -> None:
    if seed is None:
        seed = int(RNG.integers(np.iinfo(np.int64).max-100000))
    T_list = np.array_split(T,NUM_CORES)
    array_out = _run_all(L,T_list,samples,seed,**kw_sim)
    np.save(save_path,array_out)

if __name__ == '__main__':
    if sys.platform == 'win32':
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    try:
        pass
    finally:
        if sys.platform == 'win32':
            ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)
        print(f'Terminato {datetime.now()}')