#%% Functions for simulation of convective phase separation in a mean-field model
import numpy as np
import os
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import imageio
import shutil
from numba import njit

# Initialize the configuration as a completely segregated state along y direction
def initialize_seg(Lx, Ly, rhobar):
    N = np.round(rhobar*Lx*Ly).astype(int)
    config = np.zeros((Lx, Ly))  # (0:empty, 1:occupied) for each site
    config_ = config.T.reshape(Lx*Ly)
    config_[:N] = 1
    config = config_.reshape(Ly, Lx).T
    return config


# Initialize the configuration as a uniform state with small random noise
def initialize_unif(Lx, Ly, rhobar, rng):
    config = np.zeros((Lx, Ly))
    noise = rng.normal(loc=0.0, scale=0.001, size=(Lx, Ly))
    config = rhobar + noise
    config = np.clip(config, 0, 1)
    return config


# Get the inverse temperature profile with sine wave variation
def get_beta(Lx, bmean, bamp):
    xs = np.arange(Lx)
    betax = bmean-bamp*np.sin(2*np.pi*(xs+1/2)/Lx)
    betay = bmean-bamp*np.sin(2*np.pi*xs/Lx)
    return betax, betay


# Update the configuration
@njit
def update(config, beta, dt, step):
    Lx, Ly = config.shape
    betax, betay = beta
    rho = np.copy(config)
    deltax = np.zeros((Lx, Ly))
    deltay = np.zeros((Lx, Ly))
    Jx = np.zeros((Lx, Ly))
    Jy = np.zeros((Lx, Ly))

    for _ in range(step):
        for x in range(Lx):
            for y in range(Ly):
                deltax[x, y] = rho[(x+2)%Lx, y]+rho[(x+1)%Lx, (y+1)%Ly]+rho[(x+1)%Lx, (y-1)%Ly]-rho[x, (y+1)%Ly]-rho[x, (y-1)%Ly]-rho[(x-1)%Lx, y]
                deltay[x, y] = rho[x, (y+2)%Ly]+rho[(x+1)%Lx, (y+1)%Ly]+rho[(x-1)%Lx, (y+1)%Ly]-rho[(x+1)%Lx, y]-rho[(x-1)%Lx, y]-rho[x, (y-1)%Ly]
                Jx[x, y] = rho[x, y]-rho[(x+1)%Lx, y]+(rho[x, y]+rho[(x+1)%Lx, y]-2*rho[x, y]*rho[(x+1)%Lx, y])*np.tanh(betax[x]*deltax[x, y]/2)
                Jy[x, y] = rho[x, y]-rho[x, (y+1)%Ly]+(rho[x, y]+rho[x, (y+1)%Ly]-2*rho[x, y]*rho[x, (y+1)%Ly])*np.tanh(betay[x]*deltay[x, y]/2)
        for x in range(Lx):
            for y in range(Ly):
                config[x, y] -= dt*(Jx[x, y]-Jx[(x-1)%Lx, y]+Jy[x, y]-Jy[x, (y-1)%Ly])
        rho[:] = config


# Sample and save configurations
def sample_configs(dt, Lx, Ly, rhobar, bmean, bamp, total_step, observation_step, update_step, seed, init):
    if total_step % observation_step != 0:
        raise ValueError("total_step must be divisible by observation_step")
    if observation_step % update_step != 0:
        raise ValueError("observation_step must be divisible by update_step")
    rng = np.random.default_rng(seed)
    beta = get_beta(Lx, bmean, bamp)

    if init == 'seg':
        config = initialize_seg(Lx, Ly, rhobar)
    elif init == 'unif':
        config = initialize_unif(Lx, Ly, rhobar, rng)

    configs = np.zeros((total_step//observation_step+1, Lx, Ly))
    configs[0] = config
    for n in range(1, total_step//observation_step+1):
        for _ in range(observation_step//update_step):
            update(config, beta, dt, update_step)
        configs[n] = config

    np.savez_compressed('data.npz', dt=dt, Lx=Lx, Ly=Ly, rhobar=rhobar, bmean=bmean, bamp=bamp, total_step=total_step, observation_step=observation_step, update_step=update_step, seed=seed, init=init, configs=configs)


# Make a movie of snapshots
def make_movie(dt, Lx, Ly, bmean, bamp, total_step):
    betax, betay = get_beta(Lx, bmean, bamp)

    with np.load('data.npz') as data:
        configs = data['configs']

    ts = np.linspace(0, total_step*dt, len(configs))

    deltax = np.zeros((Lx, Ly))
    deltay = np.zeros((Lx, Ly))
    Jx = np.zeros((Lx, Ly))
    Jy = np.zeros((Lx, Ly))
    absJ = np.zeros((Lx, Ly))
    for n, config in enumerate(configs):
        fig, ax = plt.subplots(figsize=(4, 4), layout='compressed')

        # Calculate currents
        for x in range(Lx):
            for y in range(Ly):
                deltax[x, y] = config[(x+2)%Lx, y]+config[(x+1)%Lx, (y+1)%Ly]+config[(x+1)%Lx, (y-1)%Ly]-config[x, (y+1)%Ly]-config[x, (y-1)%Ly]-config[(x-1)%Lx, y]
                deltay[x, y] = config[x, (y+2)%Ly]+config[(x+1)%Lx, (y+1)%Ly]+config[(x-1)%Lx, (y+1)%Ly]-config[(x+1)%Lx, y]-config[(x-1)%Lx, y]-config[x, (y-1)%Ly]
                Jx[x, y] = config[x, y]-config[(x+1)%Lx, y]+(config[x, y]+config[(x+1)%Lx, y]-2*config[x, y]*config[(x+1)%Lx, y])*np.tanh(betax[x]*deltax[x, y]/2)
                Jy[x, y] = config[x, y]-config[x, (y+1)%Ly]+(config[x, y]+config[x, (y+1)%Ly]-2*config[x, y]*config[x, (y+1)%Ly])*np.tanh(betay[x]*deltay[x, y]/2)
        absJ = np.sqrt(Jx**2+Jy**2)

        # Plot the configuration
        ax.imshow(config.T, cmap='Greys', origin='lower', vmin=0, vmax=1, zorder=0)
        X, Y = np.meshgrid(np.arange(Lx), np.arange(Ly))
        norm = Normalize(vmin=absJ.min(), vmax=absJ.max())
        ax.streamplot(X, Y, Jx.T, Jy.T, cmap='viridis', linewidth=2, density=1, norm=norm, color=absJ.T, arrowstyle='simple', arrowsize=1, zorder=1)
        ax.set_xlabel(r'$x$')
        ax.set_ylabel(r'$y$')
        ax.set_xlim(-0.5, Lx-0.5)
        ax.set_ylim(-0.5, Ly-0.5)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(rf'$t={ts[n]:.3g}$')

        os.makedirs('img', exist_ok=True)
        plt.savefig(f'img/img_{n}.png', transparent=False, facecolor='white', bbox_inches='tight')
        plt.close()
    frames = []
    for n in range(len(configs)):
        frames.append(imageio.v3.imread(f'img/img_{n}.png'))
    imageio.mimsave('movie.gif', frames, duration=100, loop=0)
    shutil.rmtree('img')