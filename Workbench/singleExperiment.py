import pandas as pd
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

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

parameters_sim = {
    "p_0I"  : 0.01,
    "p_0R"  : 0.0,
    "q_S"   : 0.0,
    "q_I"   : 0.1,
    "q_R"   : 0.0,
    "gamma" : 0.2, 
    "beta"  : True 
}

changing_params_sim = {
    "beta"  : [0.2, 0.2]
}

N = 1e6

X_change, Y_change = simulate(
    Model = SIR,
    parameters_guidance = parameters_sim,
    change_param_values = changing_params_sim,
    cpts=[30],
    T = 200,
    N = N)
y_matrix = Y_change

plt.figure()
plt.plot(y_matrix[:,0,1])
plt.show()

  
parameters_guidance = parameters_sim
# parameters_guidance["gamma"] = False
parameters_guidance["p_0I"] = False
parameters_guidance["q_I"] = False


learning_rate = 0.01
n_grad_steps = 2000

change, model, cusum, loss, log_likelihoods = epic_single_change(y_matrix,
                                                N = N,
                                                Model = SIR, 
                                                parameter_guidance = parameters_guidance, 
                                                thres = np.Inf,
                                                likelihood = lambda: PAL(optimizer = lambda: tf.keras.optimizers.Adam(learning_rate = learning_rate, beta_1 = 0.8), 
                                                n_grad_steps = n_grad_steps))


plt.figure()
plt.plot(cusum)
plt.show()


np.where(cusum < -10)

plt.figure()
plt.plot(np.stack([loss[i][124] for i in np.arange(0, 2000)]))
plt.show()

#46 for 0.01

plt.close()

boundaries = [400, 800, 1200, 1600]
values = [0.05, 0.04, 0.03, 0.02, 0.01]
learning_rate_fn = tf.keras.optimizers.schedules.PiecewiseConstantDecay(boundaries, values)

change, model, cusum, loss, log_likelihoods = epic_single_change(y_matrix,
                                        N = N,
                                        Model = SIR, 
                                        parameter_guidance = parameters_guidance, 
                                        thres = np.Inf,
                                        likelihood = lambda: PAL(optimizer = lambda: tf.keras.optimizers.Adam(learning_rate = learning_rate_fn), 
                                        n_grad_steps = n_grad_steps))


plt.figure()
plt.plot(cusum)
plt.show()


np.where(cusum < -2)

plt.figure()
plt.plot(np.stack([loss[i][25] for i in np.arange(0, 2000)]))
plt.show()


plt.close()

np.quantile(cusum, q = .1)


cusumExtended = np.append(np.array([0.0], dtype="float32"), np.array(cusum))
D = cusumExtended[1:199] - (cusumExtended[0:198] + cusumExtended[2:200]) / 2
any(abs(D) > 3) # big jumps in the cusum statistic, also covers the beginning

plt.plot(D)
plt.show()





starting_values = { 
	"beta"  : [1/np.e, 1/np.e],
	"gamma" : 1/np.e,
  "q_I": 0.1,
  "p_0I": 0.01
}

starting_values = { 
	"beta"  : [1/np.e, 1/np.e],
	"gamma" : 1/np.e
}

starting_values = { 
	"beta"  : [1/np.e, 1/np.e],
}

loss_history, param_history, gradients_history = grad_optimisation(y_matrix,
																	N,
																	SIR,
																	parameters_guidance,
																	starting_values,
																	[124],
																	likelihood = lambda: PAL(optimizer = lambda: tf.keras.optimizers.Adam(learning_rate = learning_rate),
                                          														n_grad_steps = n_grad_steps)
                                                                      )


plt.plot(np.stack(loss_history))

plt.show()


loss_history, param_history, gradients_history = grad_optimisation(y_matrix,
																	N,
																	SIR,
																	parameters_guidance,
																	starting_values,
																	[50],
																	likelihood = lambda: PAL(optimizer = lambda: tf.keras.optimizers.Adam(learning_rate = learning_rate_fn),
                                          														n_grad_steps = n_grad_steps)
                                                                      )


plt.plot(np.stack(loss_history))

plt.show()

plt.plot(np.exp(np.stack(param_history['beta'])[0:,0,0]), color = "red")
plt.plot(np.exp(np.stack(param_history)[0:,0,1]), color = "orange")

#plt.plot(tf.math.sigmoid(np.stack(param_history)[0:,0,2]), color = "blue")
plt.plot(np.exp(np.stack(param_history)[0:,0,2]), color = "purple")

plt.show()

plt.plot(np.stack([gradients_history['beta'][i][0][0] for i in np.arange(0, 2000)]), color = "orange")
plt.plot(np.stack([gradients_history['beta'][i][0][1] for i in np.arange(0, 2000)]), color = "darkgreen")

plt.show()