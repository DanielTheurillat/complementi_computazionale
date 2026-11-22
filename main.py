import numpy as np
import matplotlib.pyplot as plt
from numba import jit, prange
from numpy.random import Generator

from loop_funcs import *

RNG = np.random.default_rng()

@jit(parallel=True)
def sweep_temp_fized_size(L:int, T: np.ndarray, samples: int, rng:Generator):
    num_T = T.size
    out = np.zeros((num_T,6), dtype= np.float64)
    for i in prange(num_T):
        out[i] = run_single_and_elaborate(L,T[i],samples,rng,termal=10_000)
        # print(f'Finita simul T = {T[i]:.2f}')
    return out


if __name__ == '__main__':
    T_vec = np.linspace(0.1,3.0,50)
    result = sweep_temp_fized_size(20,T_vec,10_000,RNG)
    np.save('assets/data/L_20_prova',result)
    # plt.plot(T_vec,result[:,0], '-k+')
    # plt.show()