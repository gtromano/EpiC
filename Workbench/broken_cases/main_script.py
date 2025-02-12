import pandas as pd
import numpy as np
import re
import time

#filename = "./adam0.1_0.9/adam0.1_0.9__10_beta_0.2_gamma_0.2_qI_0.1_p0I_0.01_conf_bT_gF_.csv"

filename = "Workbench/broken_cases/adam0.1_0.9/_3_beta_0.2_gamma_0.1_qI_0.1_p0I_0.01_N_1e+07_conf_bT_gF_pIF_qIF_.csv"


#### TUNING #####

# Initialize parameters guidance with extracted values by default
parameters_guidance = {
    "p_0I": 0.0,  # to be extracted from filename if available
    "p_0R": 0.0,  # remains 0.0 as per guidance
    "q_S": 0.0,   # remains 0.0 as per guidance
    "q_I": 0.0,   # to be extracted from filename if available
    "q_R": 0.0,   # remains 0.0 as per guidance
    "gamma": 0.0, # to be extracted from filename if available
    "beta": 0.0   # to be extracted from filename if available
}

# Parse learning rate, beta_1, beta_2 from the adam section in the path
learning_rate_match = re.search(r"adam(\d+\.\d+)_(\d+\.\d+)", filename)
if learning_rate_match:
    learning_rate = float(learning_rate_match.group(1))
    beta_1 = float(learning_rate_match.group(2))
    beta_2 = 0.999  # Given constant

# Extract parameter values from filename
parameter_patterns = {
    "beta": r"beta_(\d+\.\d+)",
    "gamma": r"gamma_(\d+\.\d+)",
    "q_I": r"qI_(\d+\.\d+)",
    "p_0I": r"p0I_(\d+\.\d+)",
    "N": r"N_(\d+e[+-]?\d+)"
}

# Update parameters_guidance with extracted values
for param, pattern in parameter_patterns.items():
    match = re.search(pattern, filename)
    if match:
        value = float(match.group(1))
        if param == "N":
            N = value  # Assign N separately
        elif param in parameters_guidance:
            parameters_guidance[param] = value

# Parse the conf flags to adjust parameters_guidance according to True/False settings
conf_match = conf_match = re.search(r"conf_((?:[a-zA-Z]+[TF]_?)+)", filename)
if conf_match:
    conf_flags = conf_match.group(1)
    # Map flags to parameters with True/False logic
    conf_mappings = {
        "bT": "beta",
        "gF": "gamma",
        "pIF": "p_0I",
        "qIF": "q_I"
    }

    for flag, param in conf_mappings.items():
        if flag in conf_flags:
            # 'T' means keep the value as is (already set), 'F' means set to False
                parameters_guidance[param] = False

parameters_guidance["beta"] = True

#############################################################


y = pd.read_csv(filename).x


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
plt.plot(y_matrix[:,0,1])
plt.show()

# # Define a custom learning rate schedule
# initial_lr = 0.01
# lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
# initial_learning_rate=initial_lr,
# decay_steps=500,  # Number of steps after which decay occurs
# decay_rate=0.8,   # Decay factor
# staircase=True     # If True, decays in discrete intervals
# )
# # Generate data for plotting
# steps = np.arange(0, 2000, 1)  # Training steps for learning rate

# # Evaluate learning rate schedule
# learning_rates = [lr_schedule(step).numpy() for step in steps]
# plt.plot(steps, learning_rates)
# plt.show()


tick = time.time()
learning_rate = 0.05
n_grad_steps = 10000
checkpoint = 50

change, model, cusum, loss, params_history, log_likelihoods = epic_single_change(y_matrix,
                                          N = N,
                                          Model = SIR, 
                                          parameter_guidance = parameters_guidance, 
                                          thres = np.Inf, 
                                          likelihood = lambda: PAL(optimizer = lambda: tf.keras.optimizers.Adam(learning_rate = learning_rate), 
                                                                   n_grad_steps = n_grad_steps, checkpoint = checkpoint))
  
tock = time.time()
print(tock-tick)

plt.figure()
plt.plot(cusum)
plt.show()

plt.figure()
plt.plot(loss[:,171], color = "red")
plt.plot(loss[:,100], color = "blue")
plt.plot(loss[:,199], color = "green")
plt.show()


index = tf.math.argmin(loss, axis = 0)

tf.exp(params_history["beta"][index[199], 199, :]).numpy()
tf.exp(params_history["beta"][index[100], 100, :]).numpy()
tf.exp(params_history["beta"][index[171], 171, :]).numpy()

tf.exp(params_history["gamma"][index[199], 199]).numpy()
tf.exp(params_history["gamma"][index[100], 100]).numpy()
tf.exp(params_history["gamma"][index[171], 171]).numpy()

tf.math.sigmoid(params_history["q_I"][index[199], 199]).numpy()
tf.math.sigmoid(params_history["q_I"][index[100], 100]).numpy()
tf.math.sigmoid(params_history["q_I"][index[171], 171]).numpy()

tf.math.sigmoid(params_history["p_0I"][index[199], 199]).numpy()
tf.math.sigmoid(params_history["p_0I"][index[100], 100]).numpy()
tf.math.sigmoid(params_history["p_0I"][index[171], 171]).numpy()




starting_values = { 
	"p_0I" : 0.05,
	"q_I" : 0.05,
	"beta"  : [1/np.e, 1/np.e],
	"gamma" : 1/np.e
}


loss_history, param_history, gradients_history = grad_optimisation(y_matrix,
									N,
									SIR,
									parameters_guidance,
									starting_values,
									[199],
									# likelihood = lambda: PAL(optimizer = lambda: tf.keras.optimizers.SGD(learning_rate = 0.1), 
				   					# 				     n_grad_steps = 3000))
					likelihood = lambda: PAL(optimizer = lambda: tf.keras.optimizers.Adam(learning_rate = 0.05), 
				   									     n_grad_steps = 3000))


plt.plot(np.stack(loss_history))

plt.plot(np.exp(np.stack(param_history["beta"])[0:,0,0]), color = "red")
plt.plot(np.exp(np.stack(param_history["beta"])[0:,0,1]), color = "red")

plt.plot(tf.exp(np.stack(param_history["gamma"])[0:,0]), color = "blue")
plt.plot(tf.math.sigmoid(np.stack(param_history["q_I"])[0:,0]), color = "green")
plt.plot(tf.math.sigmoid(np.stack(param_history["p_0I"])[0:,0]), color = "black")

plt.plot(tf.stack(gradients_history["q_I"])[:,0], color = "darkgreen")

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
