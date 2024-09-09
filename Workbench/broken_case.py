import pandas as pd
import numpy as np
y = pd.read_csv("./broken_1.csv").x


import sys
sys.path.append('../package/EpiC/')

from model import SIR, SIR_incidence
from likelihoods import PAL, PAL_incidence
from simulate import simulate
from utils import plot_epidemic
from epic import epic, epic_single_change
from imports_for_r import convert_infected_to_matrix


y_matrix = convert_infected_to_matrix(y)


parameters_guidance = {
    "p_0"    : [ 0.95, 0.05, 0],
    "q"     : [0, 0.1, 0],
    "gamma" : False,
    "beta"  : True
}
N = 1e6

#  THIS IS THE MULTIPLE CHANGES IMPLEMENTATION
change, model, cusum = epic_single_change(y_matrix, N =N, Model = SIR, parameter_guidance = parameters_guidance, thres = np.Inf, likelihood = PAL)

print(cusum)
print(model.export_final_parameters())