import pandas as pd
import numpy as np
import re
import time

# # this one seems to be converging to a wrong mode
# # not fixed yet! 
# filename = "Workbench/broken_cases/adam0.05_0.9/_10_beta_0.1_gamma_0.0666666666666667_qI_0.1_p0I_0.01_N_1e+07_conf_bT_gF_pIF_qIF_.csv"


# # this one converges in about 8k, but then reaches wrong mode with LR 0.05. Lowering the learning rate to 0.01 solves the large
# # spikes issue, however introduces a low spike case (less bad)
# filename = "Workbench/broken_cases/adam0.05_0.9/_3_beta_0.2_gamma_0.133333333333333_qI_0.05_p0I_0.01_N_1e+06_conf_bT_gF_pIF_qIF_.csv"


# # this one converges in about 5k, but then reaches wrong mode with LR 0.05.
# # Lowering the learning rate to 0.01 does not solves the issue 
# # # not fixed yet!

# works for grids that have a value close to 0.05, otherwise large values for q_I; 0.03 and 0.04 was not enough
filename = "Workbench/broken_cases/adam0.05_0.9/_7_beta_0.2_gamma_0.1_qI_0.05_p0I_0.01_N_1e+06_conf_bT_gF_pIF_qIF_.csv"

# works for grids that have a value close to 0.05, otherwise large values for q_I; 0.04 was enough, 0.03 was not
filename = "Workbench/broken_cases/adam0.05_0.9/_9_beta_0.2_gamma_0.1_qI_0.05_p0I_0.01_N_1e+06_conf_bT_gF_pIF_qIF_.csv"

# works for grids that have a value close to 0.05, otherwise large values for q_I; 0.04 was enough, 0.03 was not
filename = "Workbench/broken_cases/adam0.05_0.9/_10_beta_0.3_gamma_0.2_qI_0.05_p0I_0.01_N_1e+06_conf_bT_gF_pIF_qIF_.csv"

# this one I believe is a statistical false positive, as no matter increasing the learning rate or the iterations it won't change
# If you look at the data, it seems like the beta parameter blew up slightly around time 19, giving a weird peak.
# also the cusum is around 12. 
# filename = "Workbench/broken_cases/adam0.01_0.9/_3_beta_0.3_gamma_0.2_qI_0.1_p0I_0.01_N_1e+06_conf_bT_.csv"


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
from epic import epic, epic_single_change, pre_tuning, pre_tuning2
from imports_for_r import convert_infected_to_matrix
from likelihood_computation import grad_optimisation, likelihood_fixed_param
import tensorflow as tf
import matplotlib.pyplot as plt

y_matrix = convert_infected_to_matrix(y)
# plt.plot(y_matrix[:,0,1])
# plt.show()

tick = time.time()
log_likelihoods = pre_tuning2(y_matrix, N = N, Model = SIR, parameter_guidance = parameters_guidance,
                              param_grid = "model_defaults",
                              likelihood = lambda: PAL(optimizer = lambda: tf.keras.optimizers.Adam(learning_rate=learning_rate),
                                                         n_grad_steps=200))
tock = time.time()
print(tock-tick)


# tick = time.time()
# alternative_inits = pre_tuning(y_matrix, N = N, Model = SIR, parameter_guidance = parameters_guidance,
#                                param_grid = {"q_I": [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1, 0.12, 0.14, 0.16, 0.18, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6]},
#                                likelihood = lambda: PAL(optimizer = lambda: tf.keras.optimizers.Adam(learning_rate=learning_rate),
#                                                          n_grad_steps=200))
# tock = time.time()
# print(tock-tick)

tick = time.time()
log_likelihoods = pre_tuning2(y_matrix, N = N, Model = SIR, parameter_guidance = parameters_guidance,
                               param_grid = {"q_I": [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1, 0.12, 0.14, 0.16, 0.18, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6]},
                               likelihood = lambda: PAL(optimizer = lambda: tf.keras.optimizers.Adam(learning_rate=learning_rate),
                                                         n_grad_steps=200))
tock = time.time()
print(tock-tick)


n_grad_steps = 10000
tick = time.time()
change, model, cusum, loss, params_history, log_likelihoods = epic_single_change(y_matrix,
                                          N = N,
                                          Model = SIR, 
                                          parameter_guidance = parameters_guidance, 
                                          thres = np.Inf,
                                          pre_tuning_grid = {"q_I": [0.01, 0.05, 0.1, 0.5]}, 
                                          likelihood = lambda *args, **kwargs: PAL(*args, **kwargs, optimizer = lambda: tf.keras.optimizers.Adam(learning_rate = learning_rate), 
                                                                   n_grad_steps = n_grad_steps))
tock = time.time()
print(tock-tick)


# tick = time.time()
# learning_rate = 0.05
# n_grad_steps = 1000
# checkpoint = 1

# change, model, cusum, loss, params_history, log_likelihoods = epic_single_change(y_matrix,
#                                           N = N,
#                                           Model = SIR, 
#                                           parameter_guidance = parameters_guidance, 
#                                           thres = np.Inf, 
#                                           likelihood = lambda: PAL(optimizer = lambda: tf.keras.optimizers.Adam(learning_rate = learning_rate), 
#                                                                    n_grad_steps = n_grad_steps))
  
# tock = time.time()
# print(tock-tick)

# plt.figure()
# plt.plot(cusum)
# plt.show()

# plt.figure()
# plt.plot(loss[:,10], color = "red")
# plt.plot(loss[:,0], color = "blue")
# plt.plot(loss[:,199], color = "green")
# plt.show()


# does work: 0.05
alternative_inits = pre_tuning(y_matrix, N = N, Model = SIR, parameter_guidance = parameters_guidance,
                               param_grid = {"q_I": [0.01, 0.05, 0.1, 0.5]},
                               likelihood = lambda: PAL(optimizer = lambda: tf.keras.optimizers.Adam(learning_rate=learning_rate),
                                                         n_grad_steps=200))

# does not work: 0.81, 0.27
alternative_inits = pre_tuning(y_matrix, N = N, Model = SIR, parameter_guidance = parameters_guidance,
                               param_grid = {"q_I": [0.01, 0.03, 0.09, 0.27, 0.81]},
                               likelihood = lambda: PAL(optimizer = lambda: tf.keras.optimizers.Adam(learning_rate=learning_rate),
                                                         n_grad_steps=200))

# does not work: 0.64
# does work: 0.04
# does work: 0.04
alternative_inits = pre_tuning(y_matrix, N = N, Model = SIR, parameter_guidance = parameters_guidance,
                               param_grid = {"q_I": [0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64]},
                               likelihood = lambda: PAL(optimizer = lambda: tf.keras.optimizers.Adam(learning_rate=learning_rate),
                                                         n_grad_steps=200))
# does work: 0.055
# does work: 0.045
# does work: 0.045
alternative_inits = pre_tuning(y_matrix, N = N, Model = SIR, parameter_guidance = parameters_guidance,
                               param_grid = {"q_I": [0.01, 0.02, 0.045, 0.055, 0.08, 0.16, 0.32, 0.64]},
                               likelihood = lambda: PAL(optimizer = lambda: tf.keras.optimizers.Adam(learning_rate=learning_rate),
                                                         n_grad_steps=200))

tick = time.time()
alternative_inits = pre_tuning(y_matrix, N = N, Model = SIR, parameter_guidance = parameters_guidance,
                               param_grid = {"q_I": [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1, 0.12, 0.14, 0.16, 0.18, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6]},
                               likelihood = lambda: PAL(optimizer = lambda: tf.keras.optimizers.Adam(learning_rate=learning_rate),
                                                         n_grad_steps=200))
tock = time.time()
print(tock-tick)




# alternative_inits = {
#     "beta": tf.exp(params_history["beta"][index[0], 0, 1]).numpy(),
#     "gamma": 1.0/np.exp(1),
#     "q_S": 0.1,
#     "q_I": 0.1,
#     "q_R": 0.1,
#     "q_SI": 0.1,
#     "q_IR": 0.1,
#     "p_0I": 1/100,
#     "p_0R": 1/100
# }

n_grad_steps = 10000
tick = time.time()
change, model, cusum, loss, params_history, log_likelihoods = epic_single_change(y_matrix,
                                          N = N,
                                          Model = lambda *args, **kwargs: SIR(*args, **kwargs, optimisation_parameters_inits = alternative_inits), 
                                          parameter_guidance = parameters_guidance, 
                                          thres = np.Inf, 
                                          likelihood = lambda: PAL(optimizer = lambda: tf.keras.optimizers.Adam(learning_rate = learning_rate), 
                                                                   n_grad_steps = n_grad_steps))
tock = time.time()
print(tock-tick)
  
tock = time.time()
print(tock-tick)

plt.figure()
plt.plot(cusum)
plt.show()

plt.figure()
plt.plot(loss[:,10], color = "red")
plt.plot(loss[:,0], color = "blue")
plt.plot(loss[:,199], color = "green")
plt.show()


index = tf.math.argmin(loss, axis = 0)

print(tf.exp(params_history["beta"][index[199], 199, :]).numpy())
print(tf.exp(params_history["beta"][index[10], 10, :]).numpy())
print(tf.exp(params_history["beta"][index[0], 0, :]).numpy())




print(tf.exp(params_history["gamma"][index[199], 199]).numpy())
print(tf.exp(params_history["gamma"][index[100], 100]).numpy())
print(tf.exp(params_history["gamma"][index[31], 31]).numpy())

tf.math.sigmoid(params_history["q_I"][index[199], 199]).numpy()
tf.math.sigmoid(params_history["q_I"][index[100], 100]).numpy()
tf.math.sigmoid(params_history["q_I"][index[31], 31]).numpy()

tf.math.sigmoid(params_history["p_0I"][index[199], 199]).numpy()
tf.math.sigmoid(params_history["p_0I"][index[100], 100]).numpy()
tf.math.sigmoid(params_history["p_0I"][index[31], 31]).numpy()


plt.figure()
plt.plot(tf.exp(params_history["beta"][:, 199, 0]).numpy(), color = "red")
plt.plot(tf.exp(params_history["gamma"][:, 199]).numpy(), color = "orange")
plt.plot(tf.math.sigmoid(params_history["q_I"][:, 199]).numpy(), color = "blue")
plt.plot(tf.math.sigmoid(params_history["p_0I"][:, 199]).numpy(), color = "green")
plt.show()


### OLD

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