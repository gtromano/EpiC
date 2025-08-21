import tensorflow as tf
import tensorflow_probability as tfp  # Import TensorFlow Probability
import warnings  # Import warnings module

import sys
sys.path.append('package/EpiC/')

from model import SIR
from likelihoods import PAL

import numpy as np
import plotnine as p
import matplotlib.pyplot as plt
from simulate import simulate
### SIR

parameters_sim = {
"p_0I"  : 0.01,
"p_0R"  : 0.0,
"q_S"   : 0.0,
"q_I"   : 0.1,
"q_R"   : 0.0,
"gamma" : 0.13, 
"beta"  : True 
}

changing_params_sim = {
"beta"  : [0.3, 0.3]
}

pop_size = 1e10

X_change, Y_change = simulate(
	Model = SIR,
	parameters_guidance = parameters_sim,
	change_param_values = changing_params_sim,
	cpts=[99],
	T = 100,
	N = pop_size)

changing_params_sim_2 = {
"beta"  : [0.21, 0.064]
}


X_change_2, Y_change_2 = simulate(
	Model = SIR,
	parameters_guidance = parameters_sim,
	change_param_values = changing_params_sim_2,
	cpts=[31],
	T = 100,
	N = pop_size)

parameters_guidance = {
"p_0I"  : 0.01,
"p_0R"  : 0.0,
"q_S"   : 0.0,
"q_I"   : 0.1,
"q_R"   : 0.0,
"gamma" : 0.13,
"beta"  : True   # beta are changing, so both True
}

plt.plot(Y_change[:,0,1], color = "purple",   label = "I obs")
plt.plot(Y_change_2[:,0,1], color = "purple",   label = "I obs 2")
plt.legend()
plt.show()

model = SIR(parameters_guidance, pop_size, None, is_prevalence=True)
model.init_parallel_parameters(1)
    
model.params["beta"] = tf.math.log([[0.3, 0.3]])
log_likelihoods = PAL().evaluate(model, Y_change, tf.expand_dims(tf.cast(np.repeat(99, 1), dtype=tf.int32), axis=1))
_, Mu = PAL().evaluate_with_output(model, Y_change, tf.expand_dims(tf.cast(np.repeat(99, 1), dtype=tf.int32), axis=1))

model.params["beta"] = tf.math.log([[0.21, 0.064]])
log_likelihoods_2 = PAL().evaluate(model, Y_change, tf.expand_dims(tf.cast(np.repeat(31, 1), dtype=tf.int32), axis=1))
_, Mu_2 = PAL().evaluate_with_output(model, Y_change, tf.expand_dims(tf.cast(np.repeat(31, 1), dtype=tf.int32), axis=1))

plt.plot(Mu[:,0,1], color = "red",   label = "Mu")
plt.plot(Mu_2[:,0,1], color = "orange",   label = "Mu")
plt.plot(Y_change[:,0,1], color = "purple",   label = "I obs")
plt.legend()
plt.show()

print(log_likelihoods)
print(log_likelihoods_2)

print("stica")




