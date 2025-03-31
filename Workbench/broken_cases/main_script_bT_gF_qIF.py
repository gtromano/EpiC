import pandas as pd
import numpy as np
import re
import time

# Okay, beta and gamma in the same way badly, cusum okay, more steps or better starting values does not help
filename = "Workbench/broken_cases/bT_gF_qIF_ParamEstimate/_1_beta_0.2_gamma_0.2_qI_0.11_p0I_0.01_N_10000_conf_bT_gF_qIF_.csv"

# Okay, beta and gamma in the same way badly, cusum okay, more steps or better starting values does not help
filename = "Workbench/broken_cases/bT_gF_qIF_ParamEstimate/_8_beta_0.1_gamma_0.0666666666666667_qI_0.11_p0I_0.01_N_10000_conf_bT_gF_qIF_.csv"

# Okay, beta and gamma in the same way badly, cusum okay, more steps or better starting values does not help
filename = "Workbench/broken_cases/bT_gF_qIF_ParamEstimate/_8_beta_0.2_gamma_0.1_qI_0.11_p0I_0.01_N_10000_conf_bT_gF_qIF_.csv"

# Okay, beta and gamma in the same way badly, cusum okay, more steps or better starting values does not help
filename = "Workbench/broken_cases/bT_gF_qIF_ParamEstimate/_10_beta_0.2_gamma_0.2_qI_0.11_p0I_0.01_N_10000_conf_bT_gF_qIF_.csv"

# Okay, slightly negative cusum, only marginal improvements happening
filename = "Workbench/broken_cases/bT_gF_qIF_NegativeCUSUM/_5_beta_0.2_gamma_0.1_qI_0.11_p0I_0.01_N_1e+07_conf_bT_gF_qIF_.csv"

# Okay, slightly negative cusum, only marginal improvements happening
filename = "Workbench/broken_cases/bT_gF_qIF_NegativeCUSUM/_6_beta_0.2_gamma_0.1_qI_0.11_p0I_0.01_N_1e+07_conf_bT_gF_qIF_.csv"

# Okay, slightly negative cusum, only marginal improvement if more gradient steps, starting values shows bigger improvement
filename = "Workbench/broken_cases/bT_gF_qIF_NegativeCUSUM/_7_beta_0.2_gamma_0.1_qI_0.11_p0I_0.01_N_1e+07_conf_bT_gF_qIF_.csv"

# Okay, slightly above 10, still the same for other starting value and for more gradient steps
filename = "Workbench/broken_cases/bT_gF_qIF_LargeCUSUM/_3_beta_0.2_gamma_0.2_qI_0.11_p0I_0.01_N_1e+06_conf_bT_gF_qIF_.csv"

# Okay, slightly above 10, still the same for other starting value and for more gradient steps
filename = "Workbench/broken_cases/bT_gF_qIF_LargeCUSUM/_4_beta_0.2_gamma_0.133333333333333_qI_0.11_p0I_0.01_N_1e+07_conf_bT_gF_qIF_.csv"

# Okay, slightly above 10, still the same for other starting value and for more gradient steps
filename = "Workbench/broken_cases/bT_gF_qIF_LargeCUSUM/_7_beta_0.3_gamma_0.2_qI_0.11_p0I_0.01_N_1e+05_conf_bT_gF_qIF_.csv"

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

learning_rate = 0.015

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
from epic import epic, epic_single_change, pre_tuning
from imports_for_r import convert_infected_to_matrix
from likelihood_computation import grad_optimisation, likelihood_fixed_param
import tensorflow as tf
import matplotlib.pyplot as plt

y_matrix = convert_infected_to_matrix(y)
plt.plot(y_matrix[:,0,1])
plt.show()

n_grad_steps = 4000
n_grad_steps = 10000
# N = 10000

tick = time.time()
change, model, cusum, loss, params_history, log_likelihoods = epic_single_change(y_matrix,
                                          N = N,
                                          Model = SIR, 
                                          parameter_guidance = parameters_guidance, 
                                          thres = np.Inf,
                                          likelihood = lambda *args, **kwargs: PAL(*args, **kwargs, optimizer = lambda: tf.keras.optimizers.Adam(learning_rate = learning_rate), 
                                                                   n_grad_steps = n_grad_steps))
tock = time.time()
print(tock-tick)

grid = parameters_guidance.copy()
grid['beta'] = 0.3
grid['gamma'] = 0.2
grid['q_I'] = 0.11


tick = time.time()
change, model, cusum, loss, params_history, log_likelihoods = epic_single_change(y_matrix,
                                          N = N,
                                          Model = SIR, 
                                          parameter_guidance = parameters_guidance, 
                                          pre_tuning_grid = grid,
                                          thres = np.Inf,
                                          likelihood = lambda *args, **kwargs: PAL(*args, **kwargs, optimizer = lambda: tf.keras.optimizers.Adam(learning_rate = learning_rate), 
                                                                   n_grad_steps = n_grad_steps))
tock = time.time()
print(tock-tick)


plt.figure()
plt.plot(cusum)
plt.show()

model.export_final_parameters()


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