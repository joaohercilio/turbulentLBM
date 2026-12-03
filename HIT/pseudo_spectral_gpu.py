import datetime
import os
import time
import numpy as np
import cupy as cp
import h5py
import pandas as pd

cp.cuda.Device(1).use()


# ====================================================== SIMULATION PARAMETERS


N = 512
TAU = 0.51
CFL = 0.4

N_REAL = 8


# ====================================================== CALCULATED VARIABLES


delta = 2*np.pi/N
nu = (TAU - 0.5)/3*delta


# ====================================================== FOURIER SPACE DEFINITIONS


fwd = lambda a: cp.fft.rfftn(a, norm="forward")
bwd = lambda a: cp.fft.irfftn(a, s=(N, N, N), norm="forward")

kx = cp.fft.fftfreq(N, 1/N)
kz = cp.fft.rfftfreq(N, 1/N)

k = [kx[:, None, None], kx[None, :, None], kz[None, None, :]]
ik = [1j*x for x in k]
k2 = k[0]**2 + k[1]**2 + k[2]**2

inv_k2 = cp.where(k2 != 0, 1/k2, 0)

dealias = (cp.abs(k[0]) < N//3) & (cp.abs(k[1]) < N//3) & (cp.abs(k[2]) < N//3)

w = cp.where((kz == 0) | (kz == N//2), 1.0, 2.0)[None, None, :]

lin = -nu*k2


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


# ========================================================= INITIAL VELOCITY FIELD


def initial_velocity(name):
    with h5py.File(name, "r") as f:
        u = [cp.asarray(f["VTKHDF/PointData/" + c][:], dtype=cp.float64).T for c in ("ux", "uy", "uz")]
    u_hat = cp.stack([fwd(ui) for ui in u])
    return u_hat


# ========================================================= KERNELS


cross = cp.ElementwiseKernel(
    "T a, T b, T c, T d",     # in
    "T z",                    # out
    "z = a*b - c*d",
    "cross")


projection = cp.ElementwiseKernel(
    "float64 kx, float64 ky, float64 kz, float64 inv_k2, bool mask",
    "complex128 ax, complex128 ay, complex128 az",
    """
    auto p = (kx*ax + ky*ay + kz*az)*inv_k2;
    double m = mask ? 1.0 : 0.0;
    ax = (ax - kx*p)*m;
    ay = (ay - ky*p)*m;
    az = (az - kz*p)*m;
    """,
    "projection")


rk_update = cp.ElementwiseKernel(
    "complex128 nl_hat, float64 lin, float64 a, float64 b, float64 dt",
    "complex128 residual, complex128 u_hat",
    "residual = a*residual + dt*(nl_hat + lin*u_hat);      u_hat += b*residual",
    "rk_update")


modal_energy = cp.ElementwiseKernel(
    "complex128 ax, complex128 ay, complex128 az, float64 w", "float64 e",
    "e = 0.5*w*(norm(ax) + norm(ay) + norm(az))",
    "modal_energy")


modal_transfer = cp.ElementwiseKernel(
    "complex128 ax, complex128 ay, complex128 az, complex128 nx, complex128 ny, complex128 nz, float64 w",
    "float64 t",
    "t = w*(real(conj(ax)*nx) + real(conj(ay)*ny) + real(conj(az)*nz))",
    "modal_transfer")


def project(a):
    projection(k[0], k[1], k[2], inv_k2, dealias, a[0], a[1], a[2])


def nonlinear(u_hat):
    ux = bwd(u_hat[0])
    uy = bwd(u_hat[1])
    uz = bwd(u_hat[2])

    # omega = ifft (  k x u_hat  )

    omx = bwd(cross(ik[1], u_hat[2], ik[2], u_hat[1]))
    omy = bwd(cross(ik[2], u_hat[0], ik[0], u_hat[2]))
    omz = bwd(cross(ik[0], u_hat[1], ik[1], u_hat[0]))

    nl_hat = cp.empty_like(u_hat)
    nl_hat[0] = fwd(cross(uy, omz, uz, omy))
    nl_hat[1] = fwd(cross(uz, omx, ux, omz))
    nl_hat[2] = fwd(cross(ux, omy, uy, omx))

    project(nl_hat)
    return nl_hat


def energy(u_hat, w):
    return modal_energy(u_hat[0], u_hat[1], u_hat[2], w)


def transfer(u_hat, nl_hat, w):
    return modal_transfer(u_hat[0], u_hat[1], u_hat[2], nl_hat[0], nl_hat[1], nl_hat[2], w)


# ========================================================= STATISTICS


def shell_sum(a):
    return cp.bincount(shell, weights=a.ravel())[:len(kc)].get() # .get() copies from gpu to cpu


def record(t, TE, u_hat):

    E    = shell_sum(energy(u_hat, w))
    K    = E.sum()
    Om   = (E*kc**2).sum()
    eps  = 2*nu*Om
    urms = np.sqrt(2*K/3)
    lamb = np.sqrt(15*urms**2/(2*Om))
    eta  = (nu**3/(eps))**0.25
    L11  = 3*np.pi/4*np.sum(E[1:]/kc[1:])/E.sum()
    Pi   = -np.cumsum(shell_sum(transfer(u_hat, nonlinear(u_hat), w)))

    S, F, Ir, D_LL = [], [], [], []

    for n, m in zip(n_dir, m_dir):

        n_norm = n/np.linalg.norm(n)
        m_norm = m/np.linalg.norm(m)

        # gradient operator
        ikn = 1j*(n_norm[0]*k[0] + n_norm[1]*k[1] + n_norm[2]*k[2])

        # longitudinal velocity (fourier space)
        uL = n_norm[0]*u_hat[0] + n_norm[1]*u_hat[1] + n_norm[2]*u_hat[2]

        # longitudinal velocity gradient (physical space)
        dL = bwd(ikn*uL)

        # transverse velocity (fourier space)
        uT = m_norm[0]*u_hat[0] + m_norm[1]*u_hat[1] + m_norm[2]*u_hat[2]

        # transverse velocity gradient (physical space)
        dT = bwd(ikn*uT)

        # statistical moments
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

    row = [t, t/TE, K, eps, urms, lamb, urms*lamb/nu, eta, L11, L11/urms, eta/delta] + S + F + Ir

    return row, E, Pi, D_LL


# ======================================================== MAIN LOOP

os.makedirs("spectral", exist_ok=True)

te_log = pd.read_csv("initial/snapshots.dat", sep=r"\s+")["TE"]

for j in range(N_REAL):

    u_hat = residual = None    # free previous realization before loading the next
    u_hat = initial_velocity(f"initial/initial_{j}.vtkhdf")
    TE = te_log[j]
    residual = cp.zeros_like(u_hat)

    out = open(f"spectral/statistics_{j}.dat", "w")
    out.write("# " + HEADER + "\n")
    spectra = dict(t=[], E=[], Pi=[], DLL=[])

    t_out = TE*np.linspace(0, 5, 101)

    t, step = 0.0, 0
    t0 = time.time()

    RK = tuple(zip((0.0, -5/9, -153/128), (1/3, 15/16, 8/15)))

    for i in range(len(t_out)):

        while t < t_out[i] - 1e-12:

            if step % 5 == 0:
                umax = float(cp.abs(bwd(u_hat)).max())
                dt = min(CFL*delta/umax, 1/(3*nu*(N/3)**2))

            dt_step = min(dt, t_out[i] - t)
            for a, b in RK:
                nl_hat = nonlinear(u_hat)
                rk_update(nl_hat, lin, a, b, dt_step, residual, u_hat)
                del nl_hat
            t += dt_step
            step += 1

        row, E, Pi, D_LL = record(t, TE, u_hat)
        out.write(" ".join(f"{x:.10e}" for x in row) + "\n")
        out.flush()
        for key, x in zip(spectra, (t, E, Pi, D_LL)):
            spectra[key].append(x)

        eta_wall = datetime.timedelta(seconds=int((time.time() - t0)*(len(t_out) - 1 - i)/max(i, 1)))
        print(f"real={j} t/te={t/TE:.2f}  ETA={eta_wall}", flush=True)

    out.close()
    np.savez(f"spectral/spectrum_{j}.npz", t_te=np.array(spectra["t"])/TE, kc=kc, r=r_sep, N=N, nu=nu, **{key: np.array(v) for key, v in spectra.items()})

cp.cuda.Device().synchronize()
del u_hat, residual
cp.get_default_memory_pool().free_all_blocks()
cp.get_default_pinned_memory_pool().free_all_blocks()
