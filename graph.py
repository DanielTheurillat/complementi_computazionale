import numpy as np
from numba import jit
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Slider, Button
from numpy.random import Generator
from typing import Literal

import loop_funcs as lf

rng = np.random.default_rng()

@jit()
def enr_calc_term(L,T,steps,start,rng:Generator,J=1.):
    en = np.zeros(steps+1,np.float64)
    if start == 'hot':
        ltc = rng.uniform(0,2*np.pi,(L,L))
    elif start == 'cold':
        ltc = np.zeros((L,L),np.float64)
    else:
        print('opzione invalida di start')
        return en
    en[0] = lf.en_tot(ltc,L,J)
    d_theta = T*3.63942381+0.82696942
    # d_theta = T*2.89484825+0.61290291
    # d_theta = np.pi/4
    for i in range(steps):
        lf.metro_nosave(ltc,T,L**2,L,d_theta,rng,J)
        en[i+1] = lf.en_tot(ltc,L,J)
    return en/L**2

@jit()
def enr_magn_calc_term(L,T,steps,start,rng:Generator,J=1.):
    en = np.zeros(steps+1,np.float64)
    mxy = np.zeros((steps+1,2), np.float64)
    if start == 'hot':
        ltc = rng.uniform(0,2*np.pi,(L,L))
    elif start == 'cold':
        ltc = np.ones((L,L),np.float64)*rng.uniform(0,2*np.pi)
    else:
        print('opzione invalida di start')
        return en,mxy[:,0]
    en[0] = lf.en_tot(ltc,L,J)
    mxy[0] = lf.magn_tot_xy(ltc,L)
    d_theta = T*3.63942381+0.82696942
    for i in range(steps):
        lf.metro_nosave(ltc, T, L**2,L,d_theta,rng,J)
        en[i+1] = lf.en_tot(ltc,L,J)
        mxy[i+1] = lf.magn_tot_xy(ltc,L)
    en = en/L**2
    m = np.sqrt(mxy[:,0]**2 + mxy[:,1]**2)/L**2
    return en,m


def enr_on_steps(L,T,steps,start,ax:Axes|None = None, J=1.):
    if ax is None:
        fig,ax = plt.subplots()
    en = enr_calc_term(L,T,steps,start,rng,J)
    ax.plot(en,label=f'L = {L}',linewidth=2)
    return ax

def en_magn_on_steps(L,T,steps,start,ax1:Axes,ax2:Axes, J=1.):
    e,m = enr_magn_calc_term(L,T,steps,start,rng,J)
    ax1.plot(e,label=f'L = {L}',linewidth=2)
    ax2.plot(m,label=f'L = {L}',linewidth=2)
    return ax1,ax2


def live_sim(L:int, start:Literal['hot', 'cold'] = 'hot',
             ) -> None:
    if start == 'hot':
        ltc = rng.uniform(0,2*np.pi,(L,L))
    elif start == 'cold':
        ltc = np.ones((L,L))*rng.uniform(0,2*np.pi)
    else:
        raise ValueError('Opzione di iniziazzione del lattice invalida')
    stop = False
    X,Y = np.meshgrid(np.arange(L),np.arange(L))
    fig = plt.figure(figsize=(11,7.5))
    ax = fig.add_axes((0.04, 0.06, 0.6, 0.88))
    quiver = ax.quiver(X, Y, np.cos(ltc), np.sin(ltc), ltc,
            cmap = 'hsv', clim=(0,2*np.pi))
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlim(-1,L)
    ax.set_ylim(-1,L)
    ax_info = fig.add_axes((0.67,0.5,0.3,0.44))
    ax_info.set_xticks([])
    ax_info.set_yticks([])
    info_text = ax_info.text(
        0.06, 0.94, '', transform=ax_info.transAxes,
        va='top', ha='left', family='monospace', fontsize=10.5, linespacing=1.55
    )

    ax_T = fig.add_axes((0.75, 0.41, 0.2, 0.035))
    T_slider = Slider(ax=ax_T, label='Temp (T) ', valmin=0.01,
                    valmax=2.0, valinit=1, valstep=0.01)
    
    ax_steps = fig.add_axes((0.75,0.34,0.2,0.035))
    step_vals = np.concatenate((np.linspace(1/(L**2),1,20,endpoint=False),
                    np.linspace(1,30,30)))
    step_slider = Slider(ax=ax_steps, label='Step per frame', 
                    valmin=0, valmax=step_vals.size-1,
                    valinit=20, valstep=1)
    def format_slider_steps(value:float) -> None:
        step = step_vals[int(value)]
        step_slider.valtext.set_text(f'{step:.2f}' if step<1
                                     else f'{int(step)}')
        return
    format_slider_steps(20)
    step_slider.on_changed(format_slider_steps)

    ax_pause = fig.add_axes((0.67,0.23, 0.30, 0.055))
    btn_pause = Button(ax=ax_pause, label='Stop')

    ax_hot = fig.add_axes((0.67, 0.15, 0.14, 0.055))
    btn_hot = Button(ax_hot, 'Reset: Hot')

    ax_cold = fig.add_axes((0.83, 0.15, 0.14, 0.055))
    btn_cold = Button(ax_cold, 'Reset: Cold')

    def refresh_display() -> None:
        nonlocal quiver, ltc, L
        T = T_slider.val
        quiver.set_UVC(np.cos(ltc), np.sin(ltc), ltc)

        e_site = lf.en_tot(ltc, L) / (L**2)
        mx, my = lf.magn_tot_xy(ltc, L)
        mx, my = mx / (L**2), my / (L**2)
        m_site = np.hypot(mx, my)

        info_text.set_text(
            f"LATTICE INFO\n"
            f"──────────────────────────\n"
            f"Larghezza (L x L) : {L} x {L}\n"
            f"Temperatura  : {T:.2f}\n"
            f"OSSERVABILI\n"
            f"──────────────────────────\n"
            f"Energy / N   : {e_site:+.4f}\n"
            f"|M| / N      : {m_site:.4f}\n"
        )
        fig.canvas.draw_idle()
        return
    
    def toggle_pause(event) -> None:
        nonlocal stop
        stop = not stop
        btn_pause.label.set_text('Riprendi' if stop else 'Pausa')
        fig.canvas.draw_idle()
        return

    def reset_hot(event) -> None:
        nonlocal ltc
        ltc = rng.uniform(0, 2 * np.pi, (L, L))
        refresh_display()
        return
    
    def reset_cold(event) -> None:
        nonlocal ltc
        ltc = np.ones_like(ltc)*rng.uniform(0,2*np.pi)
        refresh_display()
        return

    btn_pause.on_clicked(toggle_pause)
    btn_hot.on_clicked(reset_hot)
    btn_cold.on_clicked(reset_cold)

    def update(frame:int):
        nonlocal ltc, quiver, L
        if not stop:
            T = T_slider.val
            n_step = step_vals[int(step_slider.val)]
            d_theta = T * 2.89484825 + 0.61290291
            lf.metro_nosave(ltc, T, round(n_step*L**2), L, d_theta, rng,)
            ltc = ltc%(2*np.pi)
            refresh_display()
        return quiver,info_text
    anim = FuncAnimation(fig, update, interval=100, cache_frame_data=False) # pyright: ignore[reportArgumentType]
    plt.show()


if __name__ == '__main__':
    # L = 20
    # T = 2
    # fig, (ax1,ax2) = plt.subplots(2,1,sharex=True, gridspec_kw={'hspace':0.2})
    # for i in range(3,8):
    #     ax1,ax2 = en_magn_on_steps(2**i,T,500,'hot',ax1,ax2)
    # ax1.grid()    
    # ax1.legend(loc='upper right')
    # # ax1.set_xlabel('Numero di update / L^2')
    # ax1.set_ylabel('Energia per sito',fontsize='x-large')
    # ax1.set_title(f'Andamento dell\'energia con T = {T}',fontsize='xx-large')
    # ax2.grid()    
    # # ax2.legend(loc='upper right')
    # ax2.set_xlabel('Numero di update / L^2',fontsize='x-large')
    # ax2.set_ylabel('Magnetizzazione per sito',fontsize='x-large')
    # ax2.set_title(f'Andamento della magnetizzazione con T = {T}',fontsize='xx-large')
    # fig.set_size_inches(10,8.5)
    # fig.tight_layout()
    # plt.show()
    live_sim(10)
    pass