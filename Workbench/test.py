import tensorflow as tf
import tensorflow_probability as tfp
import numpy as np
import sys


sys.path.append('package/EpiC/')
from model import AsymptoticSIR
from simulate import simulate
from likelihoods import PAL
from epic import epic_single_change
from likelihood_computation import grad_optimisation, likelihood_fixed_param


import matplotlib.pyplot as plt

# change in beta and gamma
parameters_sim = {
    "p_0I"  : 0.01,
    "p_0R"  : 0.01,
    "q_S"   : 0.0,
    "q_I"   : 0.1,
    "q_R"   : 0.0,
    "gamma" : 0.1,  # both gamma and 
    "beta"  : True   # beta are changing, so both True
}


# this bit is just for the changing parameters that do not need to be estimated
# since they're given for the simulation
changing_params_sim = {
    'beta'  : [0.2, 0.2]
}

alpha, nu = simulate(
    Model = AsymptoticSIR,
    parameters_guidance = parameters_sim,
    change_param_values=changing_params_sim,
    cpts=[100],
    T = 200,
    N = 1)

# plt.plot(alpha[:,0,0], color = "green", label = "S")
# plt.plot(alpha[:,0,1], color = "red", label = "I")
# plt.plot(alpha[:,0,2], color = "blue", label = "R") 
# plt.xlabel("Time", fontsize=14)
# plt.ylabel("Counts", fontsize=14)
# plt.legend(fontsize=14) 
# plt.show()

# # make a new figure and plot the y
# plt.plot(nu[:,0,1], color = "orange", label = "Observed Infected")
# plt.xlabel("Time", fontsize=14)
# plt.ylabel("Counts", fontsize=14)
# plt.legend(fontsize=14) 
# plt.show()  

# true model
model = AsymptoticSIR(parameters_sim, 1, None, is_prevalence=True)
model.init_parallel_parameters(1)
    
model.params["beta"] = tf.math.log([[0.2, 0.2]])
fitted_change = 50
log_likelihoods = PAL().evaluate(model, nu, tf.expand_dims(tf.cast(np.repeat(fitted_change, 1), dtype=tf.int32), axis=1))
Lambda_tm1, Lambda, Mu, Log_Likelihood_Increments = PAL().evaluate_with_output(model, nu, tf.expand_dims(tf.cast(np.repeat(fitted_change, 1), dtype=tf.int32), axis=1))

# new model
model = AsymptoticSIR(parameters_sim, 1, None, is_prevalence=True)
model.init_parallel_parameters(1)

model.params["beta"] = tf.math.log([[0.1, 0.1]])
fitted_change = 50
log_likelihoods0 = PAL().evaluate(model, nu, tf.expand_dims(tf.cast(np.repeat(fitted_change, 1), dtype=tf.int32), axis=1))
Lambda0_tm1, Lambda0, Mu0, Log_Likelihood_Increments0 = PAL().evaluate_with_output(model, nu, tf.expand_dims(tf.cast(np.repeat(fitted_change, 1), dtype=tf.int32), axis=1))



# plt.plot(Lambda[:,0,1], color = "blue",   label = "Lambda")
# plt.plot(Lambda0[:,0,1], color = "red",   label = "Lambda0")
# plt.plot(alpha[-1:,0,1], color = "green",   label = "True Infected")
# plt.show()

q0 = 0.1 * Lambda_tm1[0,0,1] / Lambda0_tm1[0,0,1]


# # plot the mu 
# plt.plot(Mu[:,0,1], color = "red",   label = "Mu")
# plt.plot(Mu0[:,0,1], color = "blue",   label = "Mu0")
# plt.plot(nu[:,0,1], color = "orange", label = "Observed Infected")
# plt.show()

# plot the log likelihood increments
plt.plot(Log_Likelihood_Increments[:,0] - Log_Likelihood_Increments0[:,0], color = "red",   label = "Difference Log Likelihood Increments")
plt.show()

# convert to numpy value
difference = Log_Likelihood_Increments[:,0] - Log_Likelihood_Increments0[:,0]
total_difference = tf.reduce_sum(difference).numpy()
print("KL:", total_difference)



parameters_sim = {
    "p_0I"  : 0.01,
    "p_0R"  : 0.01,
    "q_S"   : 0.0,
    "q_I"   : q0.numpy(),
    "q_R"   : 0.0,
    "gamma" : 0.1,  # both gamma and 
    "beta"  : True   # beta are changing, so both True
}

# new model
model = AsymptoticSIR(parameters_sim, 1, None, is_prevalence=True)
model.init_parallel_parameters(1)

model.params["beta"] = tf.math.log([[0.1, 0.1]])
# model.params["q_I"] = logit(tf.convert_to_tensor(([q0.numpy()]))


fitted_change = 50
log_likelihoods0 = PAL().evaluate(model, nu, tf.expand_dims(tf.cast(np.repeat(fitted_change, 1), dtype=tf.int32), axis=1))
Lambda0_tm1, Lambda0, Mu0, Log_Likelihood_Increments0 = PAL().evaluate_with_output(model, nu, tf.expand_dims(tf.cast(np.repeat(fitted_change, 1), dtype=tf.int32), axis=1))


Mu[:,0,1]
Mu0[:,0,1]


# plot the log likelihood increments
plt.plot(Log_Likelihood_Increments[:,0] - Log_Likelihood_Increments0[:,0], color = "red",   label = "Difference Log Likelihood Increments")
plt.show()


