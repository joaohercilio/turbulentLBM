import datetime
import os
import sys
import time
import numpy as np
import cupy as cp
import h5py

# =========================== SIMULATION PARAMETERS

N = 512
TAU = 0.51
ETA = 1

K_FORCE = 2*np.sqrt(2)

T_SPINUP = 15
T_SPACE = 5
REALIZATIONS = [int(r) for r in sys.argv[1:]] or list(range(8))

CFL = 0.6

TL = 0

# =========================== CALCULATED VARIABLES

delta = 2*np.pi/N
nu = (TAU - 0.5)/3*delta
eps = nu**3/(ETA*delta)**4

L = 2*np.pi / K_FORCE

TE = (L**2 / eps)**(1/3)

os.makedirs("initial", exist_ok=True)


# =========================== FOURIER SPACE DEFINITIONS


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
forced = (k2 > 0) & (k2 <= K_FORCE**2)
fidx = cp.nonzero(forced)    # forcing lives only on these few modes
kF = [cp.broadcast_to(x, k2.shape)[fidx] for x in k]

M = 8                        # the forced modes all fit on a small M^3 grid
fidx_M = (fidx[0] % M, fidx[1] % M, fidx[2])

lin = -nu*k2

rng = cp.random.default_rng()

NF = float(cp.sum(w*forced))
eps_star = eps/(2*NF)

b_hat = cp.zeros((3, fidx[0].size), dtype=cp.complex128)

FLOP_STEP = 27*2.5*N**3*np.log2(N**3)   # 9 FFTs per RK stage, 3 stages


# ============================== INITIAL VELOCITY FIELD


def initial_velocity():
    u_hat = cp.stack([fwd(rng.standard_normal((N, N, N)))*cp.exp(-k2/K_FORCE**2) for _ in range(3)])
    project(u_hat)
    u_hat[:, 0, 0, 0] = 0
    urms_desired = (eps*L)**(1/3)
    urms_actual  = np.sqrt(2*float(cp.sum(energy(u_hat)))/3)
    u_hat *= urms_desired/urms_actual
    return u_hat


# ============================== KERNELS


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
    """, "projection")

rk_update = cp.ElementwiseKernel(
    "complex128 nl_hat, float64 lin, float64 a, float64 b, float64 dt",
    "complex128 residual, complex128 u_hat",
    "residual = a*residual + dt*(nl_hat + lin*u_hat);      u_hat += b*residual",
    "rk_update")

modal_energy = cp.ElementwiseKernel(
    "complex128 ax, complex128 ay, complex128 az, float64 w", "float64 e",
    "e = 0.5*w*(norm(ax) + norm(ay) + norm(az))", "modal_energy")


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


def energy(u_hat):
    return modal_energy(u_hat[0], u_hat[1], u_hat[2], w)


def noise():
    return M**1.5*cp.fft.rfftn(rng.standard_normal((3, M, M, M)), axes=(1, 2, 3), norm="forward")[:, fidx_M[0], fidx_M[1], fidx_M[2]]


def forcing(dt):
    tl = max(TL, dt)
    b_hat[...] = (1 - dt/tl)*b_hat + (2*eps_star*dt/tl**2)**0.5*noise()
    f = b_hat.copy()
    projection(kF[0], kF[1], kF[2], inv_k2[fidx], dealias[fidx], f[0], f[1], f[2])
    return f


# ========================================= SAVE INITIAL CONDITION


def save(real, u_hat):
    name = f"initial/initial_{real}.vtkhdf"
    e = energy(u_hat)
    K, Om, Lk = float(cp.sum(e)), float(cp.sum(e*k2)), float(cp.sum(e*cp.sqrt(inv_k2)))
    urms = np.sqrt(2*K/3)
    lamb = np.sqrt(15*urms**2/(2*Om))
    eta = (nu**2/(2*Om))**0.25
    L11 = 3*np.pi/4*Lk/K
    u = bwd(u_hat)
    umax = float(cp.sqrt((u**2).sum(axis=0).max()))
    with h5py.File(name + ".tmp", "w") as f:
        g = f.create_group("VTKHDF")
        g.attrs["Version"] = np.array([1, 0], np.int32)
        g.attrs.create("Type", np.bytes_("ImageData"))
        g.attrs["WholeExtent"] = np.array([0, N - 1, 0, N - 1, 0, N - 1], np.int64)
        g.attrs["Origin"] = np.zeros(3)
        g.attrs["Spacing"] = np.full(3, delta)
        g.attrs["Direction"] = np.eye(3).ravel()
        p = g.create_group("PointData")
        put = lambda c, a: p.create_dataset(c, data=cp.ascontiguousarray(a.T).get())
        for c, ui in zip(("ux", "uy", "uz"), u):
            put(c, ui)
        ph = cp.zeros_like(u_hat[0])
        for i in range(3):
            for j in range(3):
                ph -= k[i]*k[j]*fwd(u[i]*u[j])
        del u, ui
        put("drho", 3*bwd(ph*inv_k2))
        del ph
        for c, (i, j) in {"sxx": (0, 0), "syy": (1, 1), "szz": (2, 2), "sxy": (0, 1), "sxz": (0, 2), "syz": (1, 2)}.items():
            put(c, bwd(0.5j*(k[j]*u_hat[i] + k[i]*u_hat[j])))

    os.rename(name + ".tmp", name)
    ReL = urms*lamb/nu
    eta_delta = eta/delta
    te = L11/urms
    Ma_max = np.sqrt(3)*umax
    with open("initial/snapshots.dat", "a") as table:
        table.write(f"{real} {ReL:.1f} {eta_delta:.3f} {te:.2f} {L11:.3f} {Ma_max:.4f}\n")


# ============================= MAIN LOOP


u_hat = initial_velocity()
residual = cp.zeros_like(u_hat)

t_save = TE*(T_SPINUP + T_SPACE*np.arange(len(REALIZATIONS)))
t, step, i = 0.0, 0, 0

RK = tuple(zip((0.0, -5/9, -153/128), (1/3, 15/16, 8/15)))

t0 = t_last = time.time()


while i < len(REALIZATIONS):

    if step % 5 == 0:
        umax = float(cp.abs(bwd(u_hat)).max())
        dt = min(CFL*delta/umax, 1/(3*nu*(N/3)**2))

    dt_step = min(dt, t_save[i] - t)
    a_F = forcing(dt_step)
    for a, b in RK:
        nl_hat = nonlinear(u_hat)
        nl_hat[:, fidx[0], fidx[1], fidx[2]] += a_F
        rk_update(nl_hat, lin, a, b, dt_step, residual, u_hat)
        del nl_hat
    t += dt_step
    step += 1

    if step % 1000 == 0:
        eps_inst = 2*nu*float(cp.sum(energy(u_hat)*k2))
        now = time.time()
        gflops = 1000*FLOP_STEP/(now - t_last)/1e9
        t_last = now
        eta_wall = datetime.timedelta(seconds=int((now - t0)*(t_save[-1] - t)/t))
        print(f"step={step} t/te={t/TE:.2f} eps/eps_T={eps_inst/eps:.3f} dt={dt:.3e} GFLOP/s={gflops:.0f} ETA={eta_wall}", flush=True)

    if t >= t_save[i] - 1e-12:
        save(REALIZATIONS[i], u_hat)
        i += 1
