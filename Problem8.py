from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from Problem6 import problem3_circle, linear_jacobian, dh_transform
from Problem7 import knot_data, optimize, sample, forward_kinematics

KNOTS = (5, 13, 37)

plt.rcParams.update({'axes.labelsize': 16, 'xtick.labelsize': 13, 'ytick.labelsize': 13, 'legend.fontsize': 12, 'lines.linewidth': 3})

# Figures go in a "figures_problem8" folder (tava com problemas em salvar as figuras)
try:
    OUT = Path(__file__).resolve().parent / "figures_problem8"
except NameError:                      # e.g. run inside a notebook
    OUT = Path.cwd() / "figures_problem8"
OUT.mkdir(exist_ok=True)

def save(fig, name):
    path = OUT / name
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print("saved:", path)

def jacobian(q, mode): #both full and linear-velocity
    if mode == "linear":
        return linear_jacobian(q)

    # Full 6x4 Jacobian, built with the same DH chain as Problem 6
    params = [(50, 0, np.pi/2), (0, 93, 0), (0, 93, 0), (0, 50, 0)]
    T = [np.eye(4)]
    for qi, (d, a, alpha) in zip(q, params):
        T.append(T[-1] @ dh_transform(qi, d, a, alpha))
    o4 = T[4][:3, 3]
    J = np.zeros((6, 4))
    for i in range(4):
        z, o = T[i][:3, 2], T[i][:3, 3]
        J[:3, i] = np.cross(z, o4 - o)
        J[3:, i] = z
    return J

def cond_along(joints, mode):
    return np.array([np.linalg.cond(jacobian(q, mode)) for q in joints])

def phi_along(joints):
    p = forward_kinematics(joints)
    return np.unwrap(np.arctan2(p[:, 2] - 120, p[:, 1]))

# Problem 3 
phi3, _, q_path = problem3_circle()
cond3_full = cond_along(q_path, mode = "full")
cond3_linear = cond_along(q_path, mode = "linear")

# Plot (two plots in one)
fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(7, 4.2), gridspec_kw={'height_ratios': [1, 1], 'hspace': 0.05})
for ax in (ax1, ax2):
    ax.plot(phi3, cond3_full, 'o-', label='full 6x4 Jacobian')
    ax.plot(phi3, cond3_linear, 'x-', label='linear 3x4 Jacobian')
    ax.grid(alpha=0.25)
ax1.set_ylim(258, 277.999)
ax2.set_ylim(0, 7.999)
ax1.spines['bottom'].set_visible(False)
ax2.spines['top'].set_visible(False)
ax1.tick_params(axis='x', bottom=False, labelbottom=False)
d = 0.015
kwargs = dict(color='k', clip_on=False, linewidth=1)
ax1.plot((-d, +d), (-d, +d), transform=ax1.transAxes, **kwargs)
ax1.plot((1-d, 1+d), (-d, +d), transform=ax1.transAxes, **kwargs)
ax2.plot((-d, +d), (1-d, 1+d), transform=ax2.transAxes, **kwargs)
ax2.plot((1-d, 1+d), (1-d, 1+d), transform=ax2.transAxes, **kwargs)
ax2.set_xlabel(r'$\varphi$ [rad]')
fig.supylabel('cond(J)')
ax1.legend()
fig.tight_layout()
save(fig, "problem8_problem3_path.png")

# Problem 7
results = {}
for n in KNOTS:
    times, q, dq = knot_data(n)
    c7 = optimize(times, q, dq)
    for method, coeffs in (("Quintic", None), ("Degree 7 + LS", c7)):
        t, joints, _ = sample(times, q, dq, coeffs)
        results[(method, n)] = (t, joints, cond_along(joints, mode="linear"), times)

all_cond = np.concatenate([cond3_linear] + [r[2] for r in results.values()])

# Overview plots versus phi
plt.rcParams.update({
    'axes.labelsize': 24,
    'axes.titlesize': 24,
    'xtick.labelsize': 20,
    'ytick.labelsize': 20,
    'legend.fontsize': 18,
    'lines.linewidth': 3
})

fig, axs = plt.subplots(2, 1, figsize=(8, 13), sharey=True)
for ax, method in zip(axs, ("Quintic", "Degree 7 + LS")):
    for n in KNOTS:
        joints = results[(method, n)][1]
        phi_t = phi_along(joints)
        ax.plot(phi_t, results[(method, n)][2], label=f'{n} knots')
    ax.plot(phi3, cond3_linear, 'ko', ms=6, label='Problem 3 path')   # already in phi
    ax.set_title(method)
    ax.set_ylabel('cond(J) - linear 3x4 Jacobian')
    ax.set_ylim(2.5, 5)
    ax.set_xlim(0, 2*np.pi)
    ax.set_xticks(np.linspace(0, 2*np.pi, 5))
    ax.set_xticklabels(['0', r'$\pi/2$', r'$\pi$', r'$3\pi/2$', r'$2\pi$'])
    ax.grid(alpha=0.25)
    ax.legend()
axs[1].set_xlabel(r'$\varphi$ [rad]')
fig.tight_layout()
save(fig, "problem8_overview.png")

# Máximos e mínimos - ver se tudo corre bem
print(f"Problem 3 path (full): min {cond3_full.min():.5f}  max {cond3_full.max():.5f}  "
      f"min q3 = {np.degrees(q_path[:, 2].min()):.1f} deg  max q3 = {np.degrees(q_path[:, 2].max()):.1f} deg")
print(f"Problem 3 path (linear): min {cond3_linear.min():.5f}  max {cond3_linear.max():.5f}  "
      f"min q3 = {np.degrees(q_path[:, 2].min()):.1f} deg  max q3 = {np.degrees(q_path[:, 2].max()):.1f} deg")
print(f"{'Method':15}{'Knots':>6}{'min cond':>11}{'max cond':>11}{'min q3 [deg]':>15}")
print("-"*58)
for method in ("Quintic", "Degree 7 + LS"):
    for n in KNOTS:
        t, joints, cd, _ = results[(method, n)]
        print(f"{method:15}{n:6d}{cd.min():11.5f}{cd.max():11.5f}"
              f"{np.degrees(joints[:, 2].min()):15.1f}")

# Singular values
def singular_values(joints, mode):
    return np.array([np.linalg.svd(jacobian(q, mode), compute_uv=False) for q in joints])

for mode in ("linear", "full"):
    S = singular_values(q_path, mode)
    print(f"\nSingular values along the Problem 3 path ({mode} Jacobian)")
    print(f"  sigma_max: {S[:, 0].min():8.3f} to {S[:, 0].max():8.3f}")
    print(f"  sigma_min: {S[:, -1].min():8.3f} to {S[:, -1].max():8.3f}")


# Singular values of the linear Jacobian for every Problem 7 trajectory
sv = {}   # (method, n) -> (phi_t, S)  with S[:, 0] = sigma_max, S[:, -1] = sigma_min
for (method, n), (t, joints, _, times) in results.items():
    sv[(method, n)] = (phi_along(joints), singular_values(joints, "linear"))

S3 = singular_values(q_path, "linear")      # Problem 3 path (37 points)

# Singular values of the linear Jacobian
print("\nSingular values of the linear Jacobian")
print(f"{'Path':22}{'sigma_max range':>24}{'sigma_min range':>24}")
print("-"*70)
print(f"{'Problem 3 (37 pts)':22}"
      f"{S3[:, 0].min():11.3f} to {S3[:, 0].max():8.3f}"
      f"{S3[:, -1].min():11.3f} to {S3[:, -1].max():8.3f}")
for method in ("Quintic", "Degree 7 + LS"):
    for n in KNOTS:
        S = sv[(method, n)][1]
        print(f"{method + ', ' + str(n) + ' knots':22}"
              f"{S[:, 0].min():11.3f} to {S[:, 0].max():8.3f}"
              f"{S[:, -1].min():11.3f} to {S[:, -1].max():8.3f}")


# Rank of the augmented Jacobian (Eq. 29) and full Jacobian
def augmented_jacobian(q):
    return np.vstack([
        linear_jacobian(q),
        [0.0, 1.0, 1.0, 1.0]
    ])

def rank_along(joints):
    rank_augmented = np.array([
        np.linalg.matrix_rank(augmented_jacobian(q)) for q in joints
    ])
    rank_full = np.array([
        np.linalg.matrix_rank(jacobian(q, "full")) for q in joints
    ])
    return rank_augmented.min(), rank_full.min()

print("\nMinimum Jacobian rank along each trajectory")
print(f"{'Path':22}{'Augmented (4x4)':>20}{'Full (6x4)':>16}")
print("-"*58)

rank_aug, rank_full = rank_along(q_path)
print(f"{'Problem 3 (37 pts)':22}{rank_aug:20d}{rank_full:16d}")

for method in ("Quintic", "Degree 7 + LS"):
    for n in KNOTS:
        joints = results[(method, n)][1]
        rank_aug, rank_full = rank_along(joints)
        print(f"{method + ', ' + str(n) + ' knots':22}"
              f"{rank_aug:20d}{rank_full:16d}")