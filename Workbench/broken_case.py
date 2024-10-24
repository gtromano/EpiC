import pandas as pd
import numpy as np


# Quick note: the broken case seems largely fixed, however there are some numerical instability issues 
# for the split at time 27, for which the Cusum goes below zero. 

y = pd.read_csv("./broken_good_est_bad_cusum.csv").x
#y = pd.read_csv("Workbench/broken_good_est_bad_cusum.csv").x


import sys
sys.path.append('../package/EpiC/')
#sys.path.append('package/EpiC/')

from model import SIR
from likelihoods import PAL
from simulate import simulate
from utils import plot_epidemic
from epic import epic, epic_single_change
from imports_for_r import convert_infected_to_matrix
from likelihood_computation import grad_optimisation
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
change, model, cusum = epic_single_change(y_matrix,
                                        N =N,
                                        Model = SIR, 
                                        parameter_guidance = parameters_guidance, 
                                        thres = np.Inf, 
                                        likelihood = lambda: PAL(n_grad_steps = 1000))

print(cusum)
print(model.export_final_parameters())


plt.plot(cusum)
plt.show()


starting_values = {
"beta"  : [1/np.e, 1/np.e],
"gamma" : 1/np.e
}


loss_history, param_history = grad_optimisation(y_matrix,
                                                N,
                                                SIR,
                                                parameters_guidance,
                                                starting_values,
                                                [27],
                                                likelihood = PAL,
                                                verbose=False)


plt.plot(np.stack(loss_history))

plt.plot(np.exp(np.stack(param_history)[0:,0,0]), color = "red")
plt.plot(np.exp(np.stack(param_history)[0:,0,1]), color = "orange")

plt.plot(np.exp(np.stack(param_history)[0:,0,2]), color = "blue")