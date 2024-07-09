import numpy as np
import tensorflow as tf

import plotnine as p
import matplotlib.pyplot as plt

import sys
sys.path.append('./package/EpiC/') # if you work from root directory
#sys.path.append('../package/EpiC/')

from utils import plot_epidemic
from epic import epic, epic_single_change
from model import SEIR_incidence
from likelihoods import PAL_incidence

import pandas as pd


data = pd.read_csv("Real_Data/Ebola/EBOLA.csv", sep =";")
ebola_I = data["onset"].values
ebola_R = data["death"].values

# Start the count from 1st March
first_march = 54
T           = np.size(ebola_I) - first_march+1 
t_star = 70

y = np.zeros((np.size(ebola_I)-first_march+1, 1, 4, 4))

y[:, 0, 1, 2] = ebola_I[first_march-1:]
y[:, 0, 2, 3] = ebola_R[first_march-1:]

plot_epidemic(y[:, 0, 1, 2])
plot_epidemic(y[:, 0, 2, 3])

# plt.plot(y[:, 0, 1, 2], color = "purple")
# plt.plot(y[:, 0, 2, 3], color = "lime")
# plt.axvline(t_star, color = "blue")
# plt.show()

# population size
N     = 5364501
# control measurements in days counting from 1st March
t_star = 70

Y_change = tf.convert_to_tensor(y, dtype = tf.float32)

## online analysis test ##
# initial population as in Lekone
parameters_guidance = {
  "p_0"    : [5364495/5364501, 6/5364501, 0, 0],
  "q"     : [[0.0, 0.0,     0.0,     0.0],
  	   [0.0, 0.0, 291/316,     0.0],
  	   [0.0, 0.0,     0.0, 236/316],
  	   [0.0, 0.0,     0.0,     0.0]],
  "rho" : False,
  "gamma" : False,  # both gamma and
  "beta"  : True   # beta are changing, so both True
}

change, model, estimate = epic(Y_change, 
                     N,
                     Model = SEIR_incidence,
                     parameter_guidance = parameters_guidance,
                     thres = 10,
                     win_size = 1,
                     first_iter=65, # check with 60
                     stop_at_first_change=True,
                     likelihood = lambda: PAL_incidence(n_grad_steps = 800),
                     verbose=True)

model.export_final_parameters()




######################
## offline analysis ##
######################

parameters_guidance = {
  "p_0"    : [5364495/5364501, 6/5364501, 0, 0],
  "q"     : [[0.0, 0.0,     0.0,     0.0],
  	   [0.0, 0.0, 291/316,     0.0],
  	   [0.0, 0.0,     0.0, 236/316],
  	   [0.0, 0.0,     0.0,     0.0]],
  "rho" : False,
  "gamma" : False,  # both gamma and
  "beta"  : True   # beta are changing, so both True
}

change, model, cusum = epic_single_change(
                     Y_change, 
                     N,
                     Model = SEIR_incidence,
                     parameter_guidance = parameters_guidance,
                     thres = 20,
                     likelihood = lambda: PAL_incidence(n_grad_steps = 800),
                     verbose=True)

my_cusum_df = pd.DataFrame({"t" : range(139), "y": y[:, 0, 1, 2],  "cusum" : cusum.numpy()})
{
  p.ggplot(my_cusum_df, p.aes(x = "t", y = "cusum")) +
    p.geom_line() + 
    p.ylim(0, 50)
}            

print(change)
out_params = model.export_final_parameters()
print("beta est:", out_params['beta'])
print("gamma est:", out_params['gamma'])
print("rho est:", out_params['rho'])
plot_epidemic(Y_change[:, 0, 1, 2], change).show()



parameters_guidance = {
  "p_0"    : False,
  "q"      : False,
  "rho"    : False,
  "gamma"  : False,  # both gamma and
  "beta"   : True   # beta are changing, so both True
}

change, model, cusum = epic_single_change(
                     Y_change, 
                     N,
                     Model = SEIR_incidence,
                     parameter_guidance = parameters_guidance,
                     thres = np.Inf,
                     likelihood = lambda: PAL_incidence(n_grad_steps = 800),
                     verbose=True)

{
  p.ggplot(pd.DataFrame({"t" : range(139), "cusum" : cusum.numpy()}), p.aes(x = "t", y = "cusum")) +
    p.geom_line()
}            

print(change)
out_params = model.export_final_parameters()
print("beta est:", out_params['beta'])
print("gamma est:", out_params['gamma'])
print("rho est:", out_params['rho'])
plot_epidemic(Y_change[:, 0, 1, 2], change).show()
