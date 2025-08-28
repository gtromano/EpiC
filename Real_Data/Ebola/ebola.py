import numpy as np
import tensorflow as tf

import plotnine as p
import matplotlib.pyplot as plt

import sys
sys.path.append('./package/EpiC/') # if you work from root directory
#sys.path.append('../package/EpiC/')

from utils import plot_epidemic
from epic import epic, epic_single_change
from model import SEIR
from simulate import simulate
from likelihoods import PAL

import pandas as pd
import pickle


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

# # initial population as in Lekone
# parameters_guidance = {
#   "p_0"    : [5364495/5364501, 6/5364501, 0, 0],
#   "q"     : [[0.0, 0.0,     0.0,     0.0],
#   	   [0.0, 0.0, 291/316,     0.0],
#   	   [0.0, 0.0,     0.0, 236/316],
#   	   [0.0, 0.0,     0.0,     0.0]],
#   "rho" : False,
#   "gamma" : False,  # both gamma and
#   "beta"  : True   # beta are changing, so both True
# }


#### THRESHOLD TUNING

threshold_tuning = False

if threshold_tuning:

	def one_run(i):
		simulation_param = {
				"p_0E"  : 2.53e-05,
				"p_0I"  : 0.0,
				"p_0R"  : 0.0,
				"q_SE"  : 0.0,
				"q_EI"  : 0.015,
				"q_IR"  : 0.013,
				"gamma" : 0.17,
				"rho"   : 0.08, 
				"beta"  : 0.399
				}
		
		
		X_matrix, Y_matrix = simulate(Model = SEIR, parameters_guidance = simulation_param, 
						change_param_values = { }, 
						cpts = [], T = 140, N = N, is_prevalence = False)
		

		parameters_guidance = {
				"p_0E"  : 2.53e-05,
				"p_0I"  : 0.0,
				"p_0R"  : 0.0,
				"q_SE"  : 0.0,
				"q_EI"  : False,
				"q_IR"  : False,
				"gamma" : False,  # both gamma and
				"rho"   : False, 
				"beta"  : True   # beta are changing, so both True
			}
						
		tau, model, cusum, loss, params_history, log_likelihoods =  epic_single_change(Y_matrix, 
						N = N, 
						Model = SEIR, 
						is_prevalence=False,
						parameter_guidance = parameters_guidance,
						pre_tuning_grid={
							"q_EI"  : [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.6],
							"q_IR"  : [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.6],
											},
						thres = np.Inf, 
						likelihood = lambda: PAL(is_prevalence=False, n_grad_steps = 1000, optimizer = lambda: tf.keras.optimizers.Adam(learning_rate=0.05)))

		print(max(cusum.numpy()))

		return max(cusum.numpy())

	from tqdm import tqdm
	multiple_runs = [one_run(i) for i in tqdm(range(100))]
	mc_thres = np.quantile(multiple_runs, q = 0.95)


	# Save mc_thres to a file
	with open("Real_Data/Ebola/mc_thres.pkl", "wb") as f:
		pickle.dump((mc_thres, multiple_runs), f)

with open("Real_Data/Ebola/mc_thres.pkl", "rb") as f:
    mc_thres, multiple_runs = pickle.load(f)
print(mc_thres)

parameters_guidance = {
        "p_0E"  : False,
        "p_0I"  : 0.0,
        "p_0R"  : 0.0,
        "q_SE"  : 0.0,
        "q_EI"  : False,
        "q_IR"  : False,
        "gamma" : False,  # both gamma and
        "rho"   : False, 
        "beta"  : True   # beta are changing, so both True
    }

tau_1, model_1, cusum_1, loss_1, params_history_1, log_likelihoods_1 = epic_single_change(Y_change, 
					N = N, 
					Model = SEIR, 
					is_prevalence=False,
					parameter_guidance = parameters_guidance,
					pre_tuning_grid={
						"q_EI"  : [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.6],
						"q_IR"  : [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.6],
					        "p_0E"  : [0.9e-07, 1.9e-07, 3.8e-07],
                                        },
					thres = mc_thres, 
					likelihood = lambda: PAL(is_prevalence=False, n_grad_steps = 8000, optimizer = lambda: tf.keras.optimizers.Adam(learning_rate=0.01)))


print(model_1.export_final_parameters())


parameters_guidance = {
        "p_0E"  : 1/N,
        "p_0I"  : 0.0,
        "p_0R"  : 0.0,
        "q_SE"  : 0.0,
        "q_EI"  : False,
        "q_IR"  : False,
        "gamma" : False,  # both gamma and
        "rho"   : False, 
        "beta"  : True   # beta are changing, so both True
    }

tau_2, model_2, cusum_2, loss_2, params_history_2, log_likelihoods_2 = epic_single_change(Y_change, 
					N = N, 
					Model = SEIR, 
					is_prevalence=False,
					parameter_guidance = parameters_guidance,
					pre_tuning_grid={
						"q_EI"  : [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.6],
						"q_IR"  : [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.6]
                                        },
					thres = mc_thres, 
					likelihood = lambda: PAL(is_prevalence=False, n_grad_steps = 8000, optimizer = lambda: tf.keras.optimizers.Adam(learning_rate=0.01)))


print(model_2.export_final_parameters())

# make model_3 with a different pre_tuning_grid for q_EI and q_IR

parameters_guidance = {
		"p_0E"  : 1/N,
		"p_0I"  : 0.0,
		"p_0R"  : 0.0,
		"q_SE"  : 0.0,
		"q_EI"  : 0.5,
		"q_IR"  : 0.41,
		"gamma" : False,  # both gamma and
		"rho"   : False, 
		"beta"  : True   # beta are changing, so both True
}

tau_3, model_3, cusum_3, loss_3, params_history_3, log_likelihoods_3 = epic_single_change(Y_change, 
					N = N, 
					Model = SEIR, 
					is_prevalence=False,
					parameter_guidance = parameters_guidance,
					thres = mc_thres, 
					likelihood = lambda: PAL(is_prevalence=False, n_grad_steps = 8000, optimizer = lambda: tf.keras.optimizers.Adam(learning_rate=0.01)))

print(model_3.export_final_parameters())

# make model_3 with a different pre_tuning_grid for q_EI and q_IR

parameters_guidance = {
	"p_0E"  : 1/N,
	"p_0I"  : 0.0,
	"p_0R"  : 0.0,
	"q_SE"  : 0.0,
	"q_EI"  : 291/316,  # as in Lekone
	"q_IR"  : 236/316,  # as in Lekone
	"gamma" : False,
	"rho"   : False, 
	"beta"  : True   # beta is changing
}

tau_4, model_4, cusum_4, loss_4, params_history_4, log_likelihoods_4 = epic_single_change(
	Y_change, 
	N = N, 
	Model = SEIR, 
	is_prevalence=False,
	parameter_guidance = parameters_guidance,
	thres = mc_thres, 
	likelihood = lambda: PAL(is_prevalence=False, n_grad_steps = 8000, optimizer = lambda: tf.keras.optimizers.Adam(learning_rate=0.01))
)

print(model_4.export_final_parameters())

parameters_guidance = {
	"p_0E"  : False,
	"p_0I"  : 0.0,
	"p_0R"  : 0.0,
	"q_SE"  : 0.0,
	"q_EI"  : 0.5,  # as in Lekone
	"q_IR"  : 0.41,  # as in Lekone
	"gamma" : False,
	"rho"   : False, 
	"beta"  : True   # beta is changing
}

tau_5, model_5, cusum_5, loss_5, params_history_5, log_likelihoods_5 = epic_single_change(
	Y_change, 
	N = N, 
	Model = SEIR, 
	is_prevalence=False,
	parameter_guidance = parameters_guidance,
	pre_tuning_grid={
			  "p_0E"  : [0.9e-07, 1.9e-07, 3.8e-07],
                        },
	thres = mc_thres, 
	likelihood = lambda: PAL(is_prevalence=False, n_grad_steps = 8000, optimizer = lambda: tf.keras.optimizers.Adam(learning_rate=0.01))
)

print(model_5.export_final_parameters())

# save the results of model_1 and model_2 to an output pickle file
with open("Real_Data/Ebola/ebola_results.pkl", "wb") as f:
	pickle.dump({
		"model_1": {
			"tau": tau_1,
			"model": model_1,
			"cusum": cusum_1,
			"loss": loss_1,
			"params_history": params_history_1,
			"log_likelihoods": log_likelihoods_1
		},
		"model_2": {
			"tau": tau_2,
			"model": model_2,
			"cusum": cusum_2,
			"loss": loss_2,
			"params_history": params_history_2,
			"log_likelihoods": log_likelihoods_2
		},
		"model_3": {
			"tau": tau_3,
			"model": model_3,
			"cusum": cusum_3,
			"loss": loss_3,
			"params_history": params_history_3,
			"log_likelihoods": log_likelihoods_3
		},
		"model_4": {
			"tau": tau_4,
			"model": model_4,
			"cusum": cusum_4,
			"loss": loss_4,
			"params_history": params_history_4,
			"log_likelihoods": log_likelihoods_4
		},
		"model_5": {
			"tau": tau_5,
			"model": model_5,
			"cusum": cusum_5,
			"loss": loss_5,
			"params_history": params_history_5,
			"log_likelihoods": log_likelihoods_5
		}
	}, f)