import numpy as np
from imm_runner_1D import run_imm

cv_levels = np.linspace(0.001, 0.1, 10)
ca_levels = np.linspace(0.01, 1.0, 10)
ct_levels = np.linspace(0.1, 5.0, 10)

best_rmse = np.inf
best_combo = None

rmse_list = []
count = 0

for q_cv in cv_levels:
    for q_ca in ca_levels:
        for q_ct in ct_levels:

            count += 1
            rmse = run_imm(q_cv, q_ca, q_ct)

            rmse_list.append(rmse)

            if rmse < best_rmse:
                best_rmse = rmse
                best_combo = (q_cv, q_ca, q_ct)

            if count % 50 == 0:
                print("Checked:", count)

print("\nBest RMSE:", best_rmse)
print("Best combination (q_cv, q_ca, q_ct):", best_combo)

# Save results
np.save("IMM/results/rmse_1d.npy", np.array(rmse_list))