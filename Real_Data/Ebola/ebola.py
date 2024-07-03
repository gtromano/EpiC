import numpy as np
import tensorflow as tf

import plotnine as p
import matplotlib.pyplot as plt

from utils import plot_epidemic
from epic import epic
from model import SEIR_incidence
from likelihoods import PAL_incidence

import pandas as pd


data = pd.read_csv("ChangePoint/Data/EBOLA.csv", sep =";")
ebola_I = data["onset"].values
ebola_R = data["death"].values

# Start the count from 1st March
first_march = 54
T           = np.size(ebola_I) - first_march+1 
t_star = 70

y = np.zeros((np.size(ebola_I)-first_march+1, 1, 4, 4))

y[:, 0, 1, 2] = ebola_I[first_march-1:]
y[:, 0, 2, 3] = ebola_R[first_march-1:]

plt.plot(y[:, 0, 1, 2], color = "purple")
plt.plot(y[:, 0, 2, 3], color = "lime")
plt.axvline(t_star, color = "blue")
plt.show()

# population size
N     = 5364501
# control measurements in days counting from 1st March
t_star = 70

Y_change = tf.convert_to_tensor(y, dtype = tf.float32)

# initial population as in Lekone
# parameters_guidance = {
# "p_0"    : [5364500/5364501, 1/5364501, 0, 0],
# "q"     : [[0.0, 0.0,     0.0,     0.0],
# 	   [0.0, 0.0, 291/316,     0.0],
# 	   [0.0, 0.0,     0.0, 236/316],
# 	   [0.0, 0.0,     0.0,     0.0]],
# "rho" : False,
# "gamma" : False,  # both gamma and 
# "beta"  : True   # beta are changing, so both True
# }

parameters_guidance = {
"p_0"    : False,
"q"      : False,
"rho"    : False,
"gamma"  : False,  # both gamma and 
"beta"   : True   # beta are changing, so both True
}


change, model = epic(Y_change, N, Model = SEIR_incidence, parameter_guidance = parameters_guidance, thres = 25, win_size=10, likelihood = lambda: PAL_incidence(n_grad_steps = 500), verbose=True)

print(change)
out_params = model.export_final_parameters()
print("beta est:", out_params['beta'])
print("gamma est:", out_params['gamma'])
print("rho est:", out_params['rho'])
plot_epidemic(Y_change[:, 0, 1, 2], change).show()
