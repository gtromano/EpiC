import pandas as pd
import numpy as np


# Quick note: the broken case seems largely fixed, however there are some numerical instability issues 
# for the split at time 27, for which the Cusum goes below zero. 

#y = pd.read_csv("./broken_good_est_bad_cusum.csv").x
y = pd.read_csv("Workbench/broken_good_est_bad_cusum.csv").x
# beta = 0.3, gamma = 0.2, p_0I = 0.01, q_I = 0.05


import sys
#sys.path.append('../package/EpiC/')
sys.path.append('package/EpiC/')

from model import SIR
from likelihoods import PAL
from simulate import simulate
from utils import plot_epidemic
from epic import epic, epic_single_change
from imports_for_r import convert_infected_to_matrix
from likelihood_computation import grad_optimisation, likelihood_fixed_param
import tensorflow as tf
import matplotlib.pyplot as plt

y_matrix = convert_infected_to_matrix(y)


# parameters_guidance = {
#     "p_0"    : [ 0.95, 0.05, 0],
#     "q"     : [0, 0.1, 0],
#     "gamma" : False,
#     "beta"  : True
# }

parameters_guidance = {
    "p_0I"  : 0.01,
    "p_0R"  : 0.0,
    "q_S"   : 0.0,
    "q_I"   : 0.05,
    "q_R"   : 0.0,
    "gamma" : False, 
    "beta"  : True 
}

N = 1e6

#  THIS IS THE MULTIPLE CHANGES IMPLEMENTATION
# change, model, cusum = epic_single_change(y_matrix,
#                                         N =N,
#                                         Model = SIR, 
#                                         parameter_guidance = parameters_guidance, 
#                                         thres = np.Inf, 
#                                         likelihood = lambda: PAL(n_grad_steps = 3000))

# print(cusum)
# print(model.export_final_parameters())


# plt.plot(cusum)
# plt.show()


starting_values = { 
	"beta"  : [1/np.e, 1/np.e],
	"gamma" : 1/np.e
}


loss_history, param_history, gradients_history = grad_optimisation(y_matrix,
																	N,
																	SIR,
																	parameters_guidance,
																	starting_values,
																	[199],
																	likelihood = lambda: PAL(optimizer = lambda: tf.keras.optimizers.Adam(learning_rate=0.1,
                                                                                       														beta_1 = 0.95,
                                                                                                                                            beta_2 = 0.999),
                                          														n_grad_steps = 3000),
																	verbose=False)


plt.plot(np.stack(loss_history))

plt.plot(np.exp(np.stack(param_history)[0:,0,0]), color = "red")
plt.plot(np.exp(np.stack(param_history)[0:,0,1]), color = "orange")

plt.plot(np.exp(np.stack(param_history)[0:,0,2]), color = "blue")

plt.plot(np.stack([gradients_history[i][0][0, 0] for i in np.arange(0, 3000)]), color = "orange")
plt.plot(np.stack([gradients_history[i][1][0] for i in np.arange(0, 3000)]), color = "darkgreen")

plt.show()

""" grid_size = 20
beta_array  = np.linspace(0.295, 0.305, grid_size)
gamma_array = np.linspace(0.195, 0.205, grid_size)

log_likelihood_nochange = np.zeros((grid_size, grid_size))
for i in range(grid_size):
	print(i)
	for j in range(grid_size):

		parameters_sim = {
			"p_0I"  : 0.01,
			"p_0R"  : 0.0,
			"q_S"   : 0.0,
			"q_I"   : 0.05,
			"q_R"   : 0.0,
			"gamma" : gamma_array[j],  # both gamma and 
			"beta"  : True   # beta are changing, so both True
		}

		changing_params_sim = {
			"beta"  : [beta_array[i], 0.3]
		}

		log_likelihood_nochange[i,j] = likelihood_fixed_param(y_matrix, N, SIR, 
						   		 parameters_sim, changing_params_sim, 
								 [199], 
								 likelihood = lambda: PAL(n_grad_steps = 500), verbose=False)
		

beta_grid, gamma_grid = np.meshgrid(beta_array, gamma_array, indexing = "ij")

fig, ax = plt.subplots(nrows=1, ncols =1, figsize=(10, 10))

ax.contourf(beta_grid, gamma_grid, log_likelihood_nochange, levels=100)

print(j)
print(j)
print(j) """