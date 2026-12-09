import sys
import numpy as np
import cupy as cp
import h5py

# ====================================================== INPUT / OUTPUT

REAL = int(sys.argv[1]) if len(sys.argv) > 1 else 0     # realization: python lbm_statistics.py 3

INPUT_FILE    = f"lbm/output_{REAL}.vtkhdf"       # LBM output (VTKHDF, time series)
STATS_FILE    = f"lbm/statistics_{REAL}.dat"
SPECTRUM_FILE = f"lbm/spectrum_{REAL}.npz"

DEVICE = REAL % 2      # even realizations on GPU 0, odd on GPU 1 (same as the LBM)
cp.cuda.Device(DEVICE).use()

# ====================================================== SIMULATION PARAMETERS

N = 512
TAU = 0.51
TE = float(np.loadtxt("initial/snapshots.dat", skiprows=1)[REAL, 3])   # eddy turnover, pseudo-spectral units
    

# ====================================================== CALCULATED VARIABLES

delta = 2*np.pi/N
nu = (TAU - 0.5)/3*delta

# ====================================================== FOURIER SPACE DEFINITIONS


fwd = lambda a: cp.fft.rfftn(a, norm="forward")
bwd = lambda a: cp.fft.irfftn(a, s=(N, N, N), norm="forward")

kx = cp.fft.fftfreq(N, 1/N)
kz = cp.fft.rfftfreq(N, 1/N)

k = [kx[:, None, None], kx[None, :, None], kz[None, None, :]]
k2 = k[0]**2 + k[1]**2 + k[2]**2

w = cp.where((kz == 0) | (kz == N//2), 1.0, 2.0)[None, None, :]

# ====================================================== STATISTICS DEFINITIONS


shell = cp.rint(cp.sqrt(k2)).astype(cp.int32).ravel()
kc = np.arange(N//2 + 1)
r_sep = np.arange(0, N//2 + 1, 2)*delta

n_dir = np.array([[1,0,0], [0,1,0], [0,0,1], [1,1,0], [1,1,1]])
m_dir = np.array([[0,1,0], [0,0,1], [1,0,0], [-1,1,0], [1,-1,0]])
HEADER = ("t t_te K eps urms lambda ReL eta L11 te eta_delta "
          "S100 S010 S001 S110 S111 "
          "F100 F010 F001 F110 F111 "
          "I100 I010 I001 I110 I111")

# ========================================================= KERNELS


modal_energy = cp.ElementwiseKernel(
    "complex128 ax, complex128 ay, complex128 az, float64 w", "float64 e",
    "e = 0.5*w*(norm(ax) + norm(ay) + norm(az))",
    "modal_energy")


def energy(u_hat, w):
    return modal_energy(u_hat[0], u_hat[1], u_hat[2], w)


# ========================================================= LBM VELOCITY FIELD


def lbm_velocity(f, i):
    # VTKHDF stores velocity as (step, z, y, x, component); transpose to (x, y, z)
    u = cp.asarray(f["VTKHDF/PointData/velocity"][i])
    return cp.stack([fwd(u[..., c].T.astype(cp.float64)) for c in range(3)])


# ========================================================= STATISTICS


def shell_sum(a):
    return cp.bincount(shell, weights=a.ravel())[:len(kc)].get()


def record(t, u_hat):

    E    = shell_sum(energy(u_hat, w))
    K    = E.sum()
    Om   = (E*kc**2).sum()
    eps  = 2*nu*Om
    urms = np.sqrt(2*K/3)
    lamb = np.sqrt(15*urms**2/(2*Om))
    eta  = (nu**3/eps)**0.25
    L11  = 3*np.pi/4*np.sum(E[1:]/kc[1:])/K

    S, F, Ir, D_LL = [], [], [], []

    for n, m in zip(n_dir, m_dir):

        n_norm = n/np.linalg.norm(n)
        m_norm = m/np.linalg.norm(m)

        ikn = 1j*(n_norm[0]*k[0] + n_norm[1]*k[1] + n_norm[2]*k[2])

        uL = n_norm[0]*u_hat[0] + n_norm[1]*u_hat[1] + n_norm[2]*u_hat[2]
        dL = bwd(ikn*uL)

        uT = m_norm[0]*u_hat[0] + m_norm[1]*u_hat[1] + m_norm[2]*u_hat[2]
        dT = bwd(ikn*uT)

        m2, m3, m4 = (float(cp.mean(dL**p)) for p in (2, 3, 4))
        t2 = float(cp.mean(dT**2))

        S.append(m3/m2**1.5)
        F.append(m4/m2**2)
        Ir.append(t2/m2)

        off = int(np.abs(n).sum())*N//2
        kn_idx = cp.rint(n[0]*k[0] + n[1]*k[1] + n[2]*k[2]).astype(cp.int64) + off
        R_hat = cp.bincount(cp.broadcast_to(kn_idx, k2.shape).ravel(), weights=(cp.abs(uL)**2*w).ravel(), minlength=2*off + 1).get()
        kn = (np.arange(2*off + 1) - off)/np.linalg.norm(n)
        R_LL = np.cos(np.outer(r_sep, kn)) @ R_hat
        D_LL.append(2*(R_LL[0] - R_LL))

    t_te = t/TE
    ReL = urms*lamb/nu

    row = [t, t_te, K, eps, urms, lamb, ReL, eta, L11, L11/urms, eta/delta] + S + F + Ir

    Ir_mean = np.mean(Ir)
    print(f"t/te={t_te:5.2f} ReL={ReL:6.1f} Ir={Ir_mean:.3f}", flush=True)
    return row, E, D_LL


# ======================================================== MAIN LOOP

out = open(STATS_FILE, "w")
out.write("# " + HEADER + "\n")
spectra = dict(t=[], E=[], DLL=[])

with h5py.File(INPUT_FILE, "r") as f:
    steps = f["VTKHDF/Steps/Values"][:]     # lattice time steps

    for i, step in enumerate(steps):
        u_hat = lbm_velocity(f, i)
        t = step*delta                      # lattice step -> pseudo-spectral time (dt = 2*pi/N)
        row, E, D_LL = record(t, u_hat)
        out.write(" ".join(f"{x:.10e}" for x in row) + "\n")
        out.flush()
        for key, x in zip(spectra, (t, E, D_LL)):
            spectra[key].append(x)


out.close()
np.savez(SPECTRUM_FILE, t_te=np.array(spectra["t"])/TE, kc=kc, r=r_sep, N=N, nu=nu, **{key: np.array(v) for key, v in spectra.items()})



