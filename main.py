import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display  # Notebook 中直接显示表格

# ----------------------------
# 基础函数
# ----------------------------
def circ_clip(x):
    return np.minimum(np.maximum(x, 0.0), 1.0)

def draw_voters_truncated_normal(N, mu=0.5, sigma=0.08):
    samples = np.random.normal(loc=mu, scale=sigma, size=N)
    samples = circ_clip(samples)
    return samples

def vote_counts_with_threshold(voters, a, b, r):
    da = np.abs(voters - a)
    db = np.abs(voters - b)
    considerA = da <= r
    considerB = db <= r
    onlyA = considerA & (~considerB)
    onlyB = considerB & (~considerA)
    both = considerA & considerB
    votesA = int(onlyA.sum())
    votesB = int(onlyB.sum())
    closerA = both & (da < db)
    closerB = both & (db < da)
    votesA += int(closerA.sum())
    votesB += int(closerB.sum())
    ties = both & (da == db)
    ties_count = int(ties.sum())
    votesA += ties_count * 0.5
    votesB += ties_count * 0.5
    turnout = int(onlyA.sum() + onlyB.sum() + both.sum())
    return votesA, votesB, turnout

def local_best_response(voters, pos_self, pos_other, r, eps=0.005):
    tests = np.array([pos_self, pos_self - eps, pos_self + eps])
    tests = circ_clip(tests)
    best_votes = -1
    best_pos = pos_self
    for p in tests:
        v_self, v_other, _ = vote_counts_with_threshold(voters, p, pos_other, r)
        if v_self > best_votes:
            best_votes = v_self
            best_pos = p
    return best_pos

def simulate_dynamics(voters, a0=0.2, b0=0.8, r=0.12, T=300, eps=0.005):
    a = a0; b = b0
    trajA = [a]; trajB = [b]
    votesA_series = []; votesB_series = []; turnout_series = []
    for t in range(T):
        a = local_best_response(voters, a, b, r, eps=eps)
        b = local_best_response(voters, b, a, r, eps=eps)
        trajA.append(a); trajB.append(b)
        vA, vB, turnout = vote_counts_with_threshold(voters, a, b, r)
        votesA_series.append(vA/len(voters)); votesB_series.append(vB/len(voters))
        turnout_series.append(turnout/len(voters))
    final_sep = abs(a - b)
    return np.array(trajA), np.array(trajB), np.array(votesA_series), np.array(votesB_series), np.array(turnout_series), final_sep

# ----------------------------
# 参数设置和模拟
# ----------------------------
N = 2000
sigmas = [0.03, 0.08, 0.15, 0.25]
rs = [0.05, 0.12, 0.25]
reps = 4
T = 300

np.random.seed(2025)
results = np.zeros((len(sigmas), len(rs), reps))
results_turnout = np.zeros_like(results)

for i, sigma in enumerate(sigmas):
    for j, r in enumerate(rs):
        for rep in range(reps):
            voters = draw_voters_truncated_normal(N, mu=0.5, sigma=sigma)
            trajA, trajB, vA_series, vB_series, turnout_series, sep = simulate_dynamics(
                voters, a0=0.2, b0=0.8, r=r, T=T, eps=0.005
            )
            results[i, j, rep] = sep
            results_turnout[i, j, rep] = turnout_series[-1]

mean_sep = results.mean(axis=2)
std_sep = results.std(axis=2)
mean_turnout = results_turnout.mean(axis=2)

# ----------------------------
# 可视化
# ----------------------------
plt.figure(figsize=(6,4))
plt.imshow(mean_sep, aspect='auto', interpolation='nearest', origin='lower')
plt.colorbar()
plt.yticks(range(len(sigmas)), [str(s) for s in sigmas])
plt.xticks(range(len(rs)), [str(r) for r in rs])
plt.title('Mean final separation (|a-b|) across sigma (rows) and r (cols)')
plt.xlabel('voting distance r')
plt.ylabel('voter sigma (dispersion)')
plt.show()

plt.figure(figsize=(6,4))
plt.imshow(mean_turnout, aspect='auto', interpolation='nearest', origin='lower')
plt.colorbar()
plt.yticks(range(len(sigmas)), [str(s) for s in sigmas])
plt.xticks(range(len(rs)), [str(r) for r in rs])
plt.title('Mean turnout fraction across sigma (rows) and r (cols)')
plt.xlabel('voting distance r')
plt.ylabel('voter sigma (dispersion)')
plt.show()

# ----------------------------
# 例子
# ----------------------------
ex_i = 1; ex_j = 1
np.random.seed(100)
voters_example = draw_voters_truncated_normal(N, mu=0.5, sigma=sigmas[ex_i])
trajA, trajB, vA_series, vB_series, turnout_series, sep = simulate_dynamics(
    voters_example, a0=0.2, b0=0.8, r=rs[ex_j], T=300, eps=0.005
)

plt.figure(figsize=(8,3))
plt.hist(voters_example, bins=80, density=True)
plt.axvline(trajA[-1], linestyle='--', linewidth=2, color='red', label='A final')
plt.axvline(trajB[-1], linestyle='--', linewidth=2, color='blue', label='B final')
plt.title(f'Example voters (sigma={sigmas[ex_i]}), final positions (r={rs[ex_j]})')
plt.xlabel('Position [0,1]')
plt.ylabel('Density')
plt.legend()
plt.show()

plt.figure(figsize=(8,3))
plt.plot(trajA, linewidth=1, label='A position')
plt.plot(trajB, linewidth=1, label='B position')
plt.title('Candidate positions over time')
plt.xlabel('Step')
plt.ylabel('Position (0..1)')
plt.legend()
plt.show()

plt.figure(figsize=(8,3))
plt.plot(vA_series, linewidth=1, label='A vote share')
plt.plot(vB_series, linewidth=1, label='B vote share')
plt.title('Vote shares over time')
plt.xlabel('Step')
plt.ylabel('Vote share')
plt.legend()
plt.show()

plt.figure(figsize=(8,3))
plt.plot(turnout_series, linewidth=1)
plt.title('Turnout fraction over time')
plt.xlabel('Step')
plt.ylabel('Turnout fraction')
plt.show()

# ----------------------------
# DataFrame 显示
# ----------------------------
rows = []
for i, sigma in enumerate(sigmas):
    for j, r in enumerate(rs):
        rows.append({
            'sigma': sigma,
            'r': r,
            'mean_sep': mean_sep[i,j],
            'std_sep': std_sep[i,j],
            'mean_turnout': mean_turnout[i,j]
        })
df = pd.DataFrame(rows)
display(df)  # Notebook 中直接显示表格

print("Representative example final: sigma=", sigmas[ex_i], " r=", rs[ex_j])
print("Final positions: A=", trajA[-1], " B=", trajB[-1], " separation=", sep)
print("Final vote shares (example): A=", vA_series[-1], " B=", vB_series[-1])
print("Final turnout (example):", turnout_series[-1])