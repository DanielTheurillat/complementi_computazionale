import numpy as np
import matplotlib.pyplot as plt
from numba import jit, prange, objmode
from numpy.random import Generator
from datetime import datetime

from loop_funcs import *

# Flag per non far andare il pc in sleep
import ctypes
import sys
ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001

RNG = np.random.default_rng()

@jit(parallel=True)
def sweep_temp_fized_size(L:int, T: np.ndarray, samples: int, rng:Generator):
    num_T = T.size
    out = np.zeros((num_T,6), dtype= np.float64)
    for i in prange(num_T):
        out[i] = run_single_and_elaborate(L,T[i],samples,rng,termal=10_000)
        # print(f'Finita simul T = {T[i]:.2f}')
    return out

@jit(parallel=True)
def run_all(L:np.ndarray, T:array_1d_float64, samples:int, 
            rng:Generator, J:float = 1., 
            start:Literal['cold','hot'] = 'cold',
            termal:int = 1_000, len_samp:int = 1, sep:int = 3
            ) -> array_3d_float64:
    num_L = L.size
    num_T = T.size
    out = np.zeros((num_L,num_T,6))
    for i in prange(num_L):
        out[i] = sweep_temp(L[i],T,samples,rng,J,start,termal,len_samp,sep)
        with objmode():
            print(datetime.now().time(), '  finito per L = ', L[i])
    return out

def save_run_all(save_path:str ,L:np.ndarray, T:array_1d_float64, samples:int,
                 rng:Generator = RNG, **kw_sim):
    array_out = run_all(L,T,samples,rng,**kw_sim)
    np.save(save_path,array_out)

if __name__ == '__main__':
    if sys.platform == 'win32':
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    # T_vec = np.linspace(0.1,3.0,50)
    # result = sweep_temp_fized_size(20,T_vec,10_000,RNG)
    # np.save('assets/data/L_20_prova',result)
    # plt.plot(T_vec,result[:,0], '-k+')
    # plt.show()
    # L_vec = np.array((20,30))
    # T_vec = np.array((0.5,1.5))
    try:
        L_vec = np.array([10,20,30,40,50,60,70,80])
        T_vec = np.linspace(0.1,3.0,50)
        out1 = sweep_temp_fized_size(70, T_vec, 10_000,RNG)
        print(datetime.now().time())
        out2 = sweep_temp_fized_size(80, T_vec, 10_000,RNG)
        np.save('assets/data/L70_T0.1-3.0-50_out1',out1)
        np.save('assets/data/L80_T0.1-3.0-50_out1',out2)


    finally:
        if sys.platform == 'win32':
            ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)
        print(f'Terminato {datetime.now()}')