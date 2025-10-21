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

plt.plot(alpha[:,0,0], color = "green", label = "S")
plt.plot(alpha[:,0,1], color = "red", label = "I")
plt.plot(alpha[:,0,2], color = "blue", label = "R") 
plt.xlabel("Time", fontsize=14)
plt.ylabel("Counts", fontsize=14)
plt.legend(fontsize=14) 
plt.show()

# make a new figure and plot the y
plt.plot(nu[:,0,1], color = "orange", label = "Observed Infected")
plt.xlabel("Time", fontsize=14)
plt.ylabel("Counts", fontsize=14)
plt.legend(fontsize=14) 
plt.show()  


# tau, model, cusum, loss, params_history, log_likelihoods = epic_single_change(nu, 
#                                                                                 N = 1,
#                                                                                 Model = AsymptoticSIR, 
#                                                             parameter_guidance= parameters_sim,
#                                                             thres = 500,  
#                                                             likelihood = lambda: PAL(optimizer = lambda: tf.keras.optimizers.Adam(learning_rate=0.05), n_grad_steps=3000),
#                                                             verbose=True)

# likelihood_est = likelihood_fixed_param(nu, 1, AsymptoticSIR, parameters_sim, changing_params_sim, [100], PAL)

model = AsymptoticSIR(parameters_sim, 1, None, is_prevalence=True)
model.init_parallel_parameters(1)
    
model.params["beta"] = tf.math.log([[0.2, 0.01]])
fitted_change = 50
log_likelihoods = PAL().evaluate(model, nu, tf.expand_dims(tf.cast(np.repeat(fitted_change, 1), dtype=tf.int32), axis=1))
Lambda, Mu, Log_Likelihood_Increments = PAL().evaluate_with_output(model, nu, tf.expand_dims(tf.cast(np.repeat(fitted_change, 1), dtype=tf.int32), axis=1))



plt.plot(Lambda[:,0,1], color = "blue",   label = "Lambda")
plt.plot(alpha[-1:,0,1], color = "green",   label = "True Infected")
plt.show()


# plot the mu 
plt.plot(Mu[:,0,1], color = "red",   label = "Mu")
plt.plot(nu[:,0,1], color = "orange", label = "Observed Infected")
plt.show()

# plot the log likelihood increments
plt.plot(-Log_Likelihood_Increments[:,0], color = "purple",   label = "Log Likelihood Increments")
plt.show()

# compute the cumulative sum of the log likelihood increments
cumsum_log_likelihoods = tf.math.cumsum(-Log_Likelihood_Increments, axis=0)
plt.plot(cumsum_log_likelihoods[:,0], color = "brown",   label = "Cumulative Log Likelihood")
plt.show()

