import datetime
import os
import time
import numpy as np
import cupy as cp
import h5py

# =========================== SIMULATION PARAMETERS

N = 64
TAU = 0.51
ETA = 1.1

K_FORCE = 2.5

T_SPINUP = 10
T_SPACE = 5
N_REAL = 8

CFL = 0.6

# =========================== CALCULATED VARIABLES

delta = 2*np.pi/N
nu = (TAU - 0.5)/3*delta
eps = nu**3/(ETA*delta)**4

L = 2*np.pi / K_FORCE

TE = (L**2 / eps)**(1/3)

print(f"nu={nu:.6e} eps={eps:.4e} tau={TAU}", flush=True)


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
k2_forced = cp.where(k2 < K_FORCE**2, k2, 0.0)


# ============================== INITIAL VELOCITY FIELD


def initial_velocity():
    rng = cp.random.default_rng()
    u_hat = cp.stack([fwd(rng.standard_normal((N, N, N)))*cp.exp(-k2/K_FORCE**2) for _ in range(3)])
    project(u_hat)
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


# ========================================= SAVE INITIAL CONDITION
def save(name, u_hat):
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
        del u
        put("drho", 3*bwd(ph*inv_k2))
        del ph
        for c, (i, j) in {"sxx": (0, 0), "syy": (1, 1), "szz": (2, 2), "sxy": (0, 1), "sxz": (0, 2), "syz": (1, 2)}.items():
            put(c, bwd(0.5j*(k[j]*u_hat[i] + k[i]*u_hat[j])))

    os.rename(name + ".tmp", name)
    ReL = urms*lamb/nu
    eta_delta = eta/delta
    te = L11/urms
    Ma_max = np.sqrt(3)*umax
    print(f"SNAPSHOT {name} ReL={ReL:.1f} eta/delta={eta_delta:.3f} L11={L11:.3f} te={te:.2f} Ma_max={Ma_max:.4f}", flush=True)


# ============================= MAIN LOOP

u_hat = initial_velocity()
residual = cp.zeros_like(u_hat)

t_save = TE*(T_SPINUP + T_SPACE*np.arange(N_REAL))
t, step, i = 0.0, 0, 0

RK = tuple(zip((0.0, -5/9, -153/128), (1/3, 15/16, 8/15)))

t0 = time.time()

os.makedirs("initial", exist_ok=True)


while i < N_REAL:

    if step % 5 == 0:
        umax = float(cp.abs(bwd(u_hat)).max())
        dt = min(CFL*delta/umax, 1/(3*nu*(N/3)**2))
        nu_f = eps/(2*float(cp.sum(energy(u_hat)*k2_forced)))
        lin = nu_f*k2_forced - nu*k2

    dt_step = min(dt, t_save[i] - t)
    for a, b in RK:
        nl_hat = nonlinear(u_hat)
        rk_update(nl_hat, lin, a, b, dt_step, residual, u_hat)
    t += dt_step
    step += 1

    if step % 1000 == 0:
        eta_wall = (time.time() - t0)*(t_save[-1] - t)/t
        print(f"step={step} t/te={t/TE:.2f} nu_f/nu={nu_f/nu:.2f} dt={dt:.3e} ETA={datetime.timedelta(seconds=int(eta_wall))}", flush=True)

    if t >= t_save[i] - 1e-12:
        save(f"initial/initial_{i}.vtkhdf", u_hat)
        i += 1
