import numpy as np
from numba import jit,prange
from typing import Literal
from numpy.random import Generator

array_1d_float64 = np.ndarray[tuple[int],np.dtype[np.float64]]
array_2d_float64 = np.ndarray[tuple[int,int],np.dtype[np.float64]]
array_3d_float64 = np.ndarray[tuple[int,int,int],np.dtype[np.float64]]

RNG = np.random.default_rng()

@jit()
def en_tot(ltc:array_2d_float64,
            L:int,J:float=1,
           )-> float:
    """
    Calcolo dell'energia totale tramite semplice loop.
    Si considerano Periodic Boundary Conditions.
    **Ritorna l'energia totale, non per sito**.

    :params ltc: Matrice della configurazione di cui si vuole 
        calcolare l'energia totale. Deve essere quadrata. Ogni 
        entrata della matrice corrisponde all'angolo dello spin 
        in quella posizione del lattice.
    :type ltc: ndarray

    :params L: Larghezza del lattice.
    :type L: int

    :type J: float
    :params J: Costante di coupling, default J=1
    
    :rtype: float
    :return: Valore calcolato dell'energia totale.
    """
    s = 0
    for i in range(L):
        for j in range(L-1):
            s += np.cos(ltc[i,j]-ltc[i,j+1])
            s += np.cos(ltc[j,i]-ltc[j+1,i])
        s += np.cos(ltc[0,i]-ltc[-1,i])
        s += np.cos(ltc[i,0]-ltc[i,-1])
    return s*-J


@jit()
def magn_tot_xy(ltc:array_2d_float64,L:int) -> tuple[float,float]:
    """
    Calcolo della magnetizzazione lungo i due assi.

    :param ltc: Matrice della configurazione di cui si vuole 
        calcolare la magnetizzazione. Deve essere quadrata. Ogni 
        entrata della matrice corrisponde all'angolo dello spin in 
        quella posizione del lattice.
    :type ltc: ndarray

    :param L: Larghezza del lattice.
    :type L: int

    :return: Valore della magnetizzazione lungo l'asse x e l'asse y.
    :rtype: float,float
    """
    mx,my = 0,0
    for i in range(L):
        for j in range(L):
            mx += np.cos(ltc[i,j])
            my += np.sin(ltc[i,j])
    return mx,my


@jit()
def metro_savestate(ltc:array_2d_float64, T:float, num_update:int,
               L:int, d_theta:float, rng:Generator, J:float=1.
               ) -> tuple[array_1d_float64,array_2d_float64]:
    """
    Funzione che esegue il loop di update dell'algoritmo 
    di Metropolis. L'update sull'array viene eseguito come effetto
    collaterale della funzione. Fornisce in output vettori contenenti
    la variazione dell'energia e magnetizzazione ad ogni step.

    :params ltc: Matrice della configurazione a cui si vuole 
        applicare l'update di Metropolis. Deve essere quadrata.
        Ogni entrata della matrice corrisponde all'angolo dello
        spin in quella posizione del lattice.
    :type ltc: ndarray

    :params T: Temperatura della simulazione del sistema
    :type T: float

    :params steps: Numero di steps di ripetizione dell'algoritmo.
    :type steps: int
    
    :params L: Larghezza del reticolo.
    :type L: int

    :params d_theta: Larghezza della distribuzione uniforme
        `[-d_theta, d_theta]` da cui si prende l'aggiornamento
        random dell'angolo.

    :params rng: Generatore di numeri casuale di numpy.
    :type rng: Generator

    :params J: Costante di coupling del modello.
    :type J: float

    :return: e_vec,mxy_vec.
        Ritorna i vettori contenenti l'energia e la 
        magnetizzazione(lungo i due assi x e y) ad
        ogni update. Hanno dimensione `num_update`,
        `num_update,2`.
    :rtype: ndarry,ndarry
    """
    # Creazione dei vettori per registrare l'energia
    # e la magnetizzazione
    e_vec = np.zeros(num_update+1,np.float64)
    mxy_vec = np.zeros((num_update+1,2),np.float64)
    e_vec[0] = en_tot(ltc,L,J)
    mxy_vec[0] = magn_tot_xy(ltc,L)
    # trovata in maniera empirica relazione tra temperatura e
    # dimensione dell'intervallo da cui campionare la variazione
    # random dello spin.
    
    # delta_step = T*3.63942381+0.82696942

    #loop di update della configurazione
    for i in range(1,num_update+1):
        # estrazione di numeri casuali per quale posizione
        # aggiornare e di quanto cambiarla
        x = rng.integers(0,L)
        y = rng.integers(0,L)
        t_o = ltc[x,y]
        t_n = t_o + rng.uniform(-d_theta,d_theta)
        # calcolo dei vicini
        up = ltc[(x-1)%L,y]
        down = ltc[(x+1)%L,y]
        left = ltc[x,(y-1)%L]
        right = ltc[x,(y+1)%L]
        # calcolo della differenza di energia tra il vecchio e
        # il possibile nuovo
        E_o = -J*(np.cos(t_o-up)+np.cos(t_o-down)+
                 np.cos(t_o-left)+np.cos(t_o-right))
        E_n = -J*(np.cos(t_n-up)+np.cos(t_n-down)+
                 np.cos(t_n-left)+np.cos(t_n-right))
        delta_E = E_n - E_o
        # calcolo della differenza nella magnetizzazione
        delta_mx = np.cos(t_n)-np.cos(t_o)
        delta_my = np.sin(t_n)-np.sin(t_o)
        # condizioni di accettamento della variazione dello spin
        if delta_E <= 0:
            ltc[x,y] = t_n
            e_vec[i] = delta_E
            mxy_vec[i] = (delta_mx,delta_my)
        elif (rng.uniform()<np.exp(-delta_E/T)):
            ltc[x,y] = t_n
            e_vec[i] = delta_E
            mxy_vec[i] = (delta_mx,delta_my)
    return e_vec.cumsum(),mxy_vec.cumsum(0)

@jit()
def metro_nosave(ltc:array_2d_float64, T:float, steps:int,
               L:int, d_theta:float, rng:Generator, J:float=1.
               ) -> None:
    """
    Funzione che esegue il loop di update dell'algoritmo di Metropolis.
    Non salva nessuna informazione sugli stati, le modifiche all'array
    della configurazione avviene come effetto collaterale.

    :params ltc: Matrice della configurazione a cui si vuole applicare
        l'update di Metropolis. Deve essere quadrata. Ogni entrata 
        della matrice corrisponde all'angolo dello spin in quella 
        posizione del lattice.
    :type ltc: ndarray

    :params T: Temperatura della simulazione del sistema
    :type T: float

    :params steps: Numero di update locali.
    :type steps: int
    
    :params L: Larghezza del reticolo.
    :type L: int

    :params d_theta: Larghezza della distribuzione uniforme
        `[-d_theta, d_theta]` da cui si prende l'aggiornamento
        random dell'angolo.

    :params rng: Generatore di numeri casuale di numpy.
    :type rng: Generator

    :params J: Costante di coupling del modello.
    :type J: float

    :return: None
    """
    # delta_step = T*3.63942381+0.82696942
    for _ in range(steps):
        x = rng.integers(0,L)
        y = rng.integers(0,L)
        t_o = ltc[x,y]
        t_n = t_o + rng.uniform(-d_theta,d_theta)
        # t_n = t_o + rng.normal(0,np.pi/6)
        up = ltc[(x-1)%L,y]
        down = ltc[(x+1)%L,y]
        left = ltc[x,(y-1)%L]
        right = ltc[x,(y+1)%L]
        E_o = -J*(np.cos(t_o-up)+np.cos(t_o-down)+
                 np.cos(t_o-left)+np.cos(t_o-right))
        E_n = -J*(np.cos(t_n-up)+np.cos(t_n-down)+
                 np.cos(t_n-left)+np.cos(t_n-right))
        delta_E = E_n - E_o
        if delta_E <= 0:
            ltc[x,y] = t_n
        elif (rng.uniform()<np.exp(-delta_E/T)):
            ltc[x,y] = t_n
    return


@jit()
def run_single(L:int, T:float, samples:int, rng:Generator,
               start:Literal['cold','hot'] = 'cold', J:float = 1.,
               termal:int = 1000, len_samp:int = 1,
               separation:int = 3,
               ) -> tuple[array_1d_float64,array_2d_float64]:
    """
    Funzione che esegue una simulazione intera di una 
    configurazione di una data grandezza e ad una data 
    temperatura. L'energia e la magnetizzazione vengono
    mediate su uno step intero, saltando di 3 step per
    ogni `samples`, in modo da scorrelare le configurazioni.
    Il tempo di termalizzazione è 1000 steps.

    :params L: Larghezza del reticolo.
    :type L: int

    :params T: Temperatura della simulazione.
    :type T: float

    :params samples: Numero di campionamenti da eseguire.
    :type samples: int

    :params rng: Generatore di numeri casuale da usare.
    :type rng: Generator

    :params start: Tipo di configurazione di partenza.
        Default `'cold'` ovvero spin tutti allineati
        ad una direzione randomica. Altrimenti `'hot'`
        ovvero spin distribuiti uniformemente.
    :type start: 'cold','hot'

    :params J: Costante di coupling del modello. Default 1.0.
    :type J: float

    :params termal: Numero di step di termalizzazione.
        default 1000.
    :type termal: int

    :params len_samp: Numero step da cui mediare i valori
        di energia e magnetizzazione per una misura singola.
        Default 1.
    :type len_samp: int

    :params separation: Numero di steps da lasciare tra misure
        successive. Default 3.

        
    :return en_out, magn_xy_out: Valori dell'energia e della 
        magnetizzazione totali lungo i due assi. L'array `en_out`
        ha dimensione `(samples)`. L'array `magn_xy_out` ha
        dimensioni `(samples,2)`.
    :return type: ndarray, ndarray
    """
    # creazione array di spin
    if start == 'hot':
        ltc = rng.uniform(0,2*np.pi,(L,L))
    elif start == 'cold':
        ltc = np.ones((L,L),np.float64)*rng.uniform(0,2*np.pi)
    else:
        print('Start scelto non esistente, scegliere hot oppure cold')
        return
    L2 = L**2
    # creazione array di energia e magnetizzazione di output
    en_out = np.zeros(samples,np.float64)
    magn_xy_out = np.zeros((samples,2),np.float64)
    # la configurazione viene termalizzata con termal step
    # la larghezza dell'intervallo di campionamento è determinata
    # da questa formula empirica ricavata tramite alcune simulazioni
    d_theta = T*3.63942381+0.82696942
    metro_nosave(ltc,T,termal*L2,L,d_theta,rng,J)

    # nuova larghezza dopo la termalizzazione
    d_theta = T*2.89484825+0.61290291
    # loop di acquisizione delle quantità da misurare
    for i in range(samples):
        # separation step per ottenere un nuovo insieme di configurazioni
        # scorrelate
        metro_nosave(ltc,T,separation*L2,L,d_theta,rng,J)

        # len_samp step da cui si mediano l'energia e magnetizzazione
        e,mxy = metro_savestate(ltc,T,len_samp*L2,L,d_theta,rng,J)
        en_out[i] = e.mean()
        magn_xy_out[i,0] = mxy[:,0].mean()
        magn_xy_out[i,1] = mxy[:,1].mean()    
    return en_out,magn_xy_out


@jit()
def run_single_and_elaborate(L:int, T:float, samples:int,
            rng:Generator, start:Literal['cold','hot'] = 'cold',
            J:float = 1., termal:int = 1000, len_samp:int = 1,
            separation:int = 3,
            ) -> array_1d_float64:
    """
    Wrapper della funzione `run_single` che restituisce
    direttamente i valori calcolati di energia e sua std,
    magnetizzazione e sua std, suscettività e calore specifico.
    """
    out = np.zeros(6,np.float64)
    en, mxy = run_single(L,T,samples,rng,start,J,termal,len_samp,separation)
    m = np.sqrt(mxy[:,0]**2+mxy[:,1]**2)
    # Energia per sito
    out[0] = (en/L**2).mean()
    # Deviazione standard Energia per sito
    out[1] = (en/L**2).std()
    # Magnetizzazione per sito
    out[2] = (m/L**2).mean()
    # Deviazione standard magnetizzazioe per sito
    out[3] = (m/L**2).std()
    # Calore specifico
    out[4] = ((en**2).mean()-en.mean()**2)/(L*T)**2
    # Suscettività magnetica
    out[5] = ((m**2).mean()-m.mean()**2)/(T*L**2)
    return out

@jit()
def inner_run_single(ltc:array_2d_float64, L:int, T:int,
            samples:int, rng:Generator, J:float = 1.,
            len_samp:int = 1, sep:int = 3, termal:int = 1000,
            ) -> array_1d_float64:
    
    out = np.zeros(6,np.float64)
    L2 = L**2
    en = np.zeros(samples,np.float64)
    magn_xy = np.zeros((samples,2),np.float64)

    d_theta = T*3.63942381+0.82696942
    metro_nosave(ltc,T,termal*L2,L,d_theta,rng,J)

    d_theta = T*2.89484825+0.61290291
    for i in range(samples):
        # separation step per ottenere un nuovo insieme di configurazioni
        # scorrelate
        metro_nosave(ltc,T,sep*L2,L,d_theta,rng,J)

        # len_samp step da cui si mediano l'energia e magnetizzazione
        e,mxy = metro_savestate(ltc,T,len_samp*L2,L,d_theta,rng,J)
        en[i] = e.mean()
        magn_xy[i,0] = mxy[:,0].mean()
        magn_xy[i,1] = mxy[:,1].mean()

    m = np.sqrt(magn_xy[:,0]**2+magn_xy[:,1]**2)
    # Energia per sito
    out[0] = (en/L**2).mean()
    # Deviazione standard Energia per sito
    out[1] = (en/L**2).std()
    # Magnetizzazione per sito
    out[2] = (m/L**2).mean()
    # Deviazione standard magnetizzazioe per sito
    out[3] = (m/L**2).std()
    # Calore specifico
    out[4] = ((en**2).mean()-en.mean()**2)/(L*T)**2
    # Suscettività magnetica
    out[5] = ((m**2).mean()-m.mean()**2)/(T*L**2)
    return out

@jit()
def sweep_temp(L:int, T:array_1d_float64, samples:int, rng:Generator,
            J:float = 1., start:Literal['cold','hot'] = 'cold',
            bw_termal:int = 100, len_samp:int = 1, sep:int = 3,
            in_termal:int = 10_000,
            ) -> array_2d_float64:
    num_T = T.size
    out = np.zeros((num_T,7), dtype=np.float64)
    out[:,0] = T
    if start == 'cold':
        ltc = np.ones((L,L), dtype=np.float64)*rng.uniform(0,2*np.pi)
    elif start == 'hot':
        ltc = rng.uniform(low=0,high=2*np.pi,size=(L,L))
    else: print('start scelto non supportato')
    #termalizzazione
    d_theta = T[0]*3.63942381+0.82696942
    metro_nosave(ltc,T[0],in_termal*L**2,L,d_theta,rng,J)

    for i in range(num_T):
        out[i,1:] = inner_run_single(ltc,L,T[i],samples,rng,J,len_samp,
                sep, bw_termal)
    return out


    
@jit()
def __size_test(rng):
    T = 0.89
    L = 100 
    # ltc = rng.uniform(0,2*np.pi,(L,L))
    ltc = np.zeros((L,L),np.float64)
    acc=0
    step = 200
    tot = step*L**2
    # per termalizzazione
    delta_step = T*3.63942381+0.82696942
    for _ in range(L**2*100):
        x,y = rng.integers(0,L,size=2)
        t_o = ltc[x,y]
        t_n = t_o + rng.uniform(-delta_step,delta_step)
        # t_n = t_o + rng.normal(0,np.pi/6)
        up = ltc[(x-1)%L,y]
        down = ltc[(x+1)%L,y]
        left = ltc[x,(y-1)%L]
        right = ltc[x,(y+1)%L]
        E_o = (np.cos(t_o-up)+np.cos(t_o-down)+
                 np.cos(t_o-left)+np.cos(t_o-right))
        E_n = (np.cos(t_n-up)+np.cos(t_n-down)+
                 np.cos(t_n-left)+np.cos(t_n-right))
        delta_E = E_n - E_o
        if delta_E <= 0:
            ltc[x,y] = t_n
        elif (rng.uniform()<np.exp(-delta_E/T)):
            ltc[x,y] = t_n
    delta_step = T*2.89484825+0.61290291
    for _ in range(tot):
        x,y = rng.integers(0,L,size=2)
        t_o = ltc[x,y]
        t_n = t_o + rng.uniform(-delta_step,delta_step)
        # t_n = t_o + rng.normal(0,np.pi/6)
        up = ltc[(x-1)%L,y]
        down = ltc[(x+1)%L,y]
        left = ltc[x,(y-1)%L]
        right = ltc[x,(y+1)%L]
        E_o = (np.cos(t_o-up)+np.cos(t_o-down)+
                 np.cos(t_o-left)+np.cos(t_o-right))
        E_n = (np.cos(t_n-up)+np.cos(t_n-down)+
                 np.cos(t_n-left)+np.cos(t_n-right))
        delta_E = E_n - E_o
        if delta_E <= 0:
            ltc[x,y] = t_n
            acc+=1
        elif (rng.uniform()<np.exp(-delta_E/T)):
            ltc[x,y] = t_n
            acc+=1
    print(acc/tot)

if __name__ == '__main__':
    L = 20
    T = 0.1
    __size_test(RNG)
    # e,mxy = simul_sing(L,T,1000,RNG)
    # m = np.sqrt(mxy[:,0]**2+mxy[:,1]**2)
    # print(f'en media = {e.mean()/L**2:.4f}')
    # print(f'magn media = {m.mean()/L**2:.4f}')
    # cv = ((e**2).mean() - (e.mean())**2)/(L*T)**2
    # chi = ((m**2).mean() - (m.mean())**2)/(L**2*T)
    # print(f'C_v = {cv:.4f}')
    # print(f'Chi = {chi:.4f}')