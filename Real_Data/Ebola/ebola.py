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
					likelihood = lambda: PAL(is_prevalence=False, n_grad_steps = 3000, optimizer = lambda: tf.keras.optimizers.Adam(learning_rate=0.01)))


print(model_2.export_final_parameters())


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
		}
	}, f)


#### multiple change implementation ####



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

out_1 = epic(Y_change, 
					N = N, 
					Model = SEIR, 
					is_prevalence=False,
					win_size = 7,
					parameter_guidance = parameters_guidance,
					pre_tuning_grid={
						"q_EI"  : [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.6],
						"q_IR"  : [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.6],
					        "p_0E"  : [0.9e-07, 1.9e-07, 3.8e-07],
                                        },
					thres = 15,
					verbose = True,
					likelihood = lambda: PAL(is_prevalence=False, n_grad_steps = 3000, optimizer = lambda: tf.keras.optimizers.Adam(learning_rate=0.01)))


print(out_1[0])
print(out_1[1].export_final_parameters())



out_2 = epic(Y_change, 
					N = N, 
					Model = SEIR, 
					is_prevalence=False,
					win_size = 60,
					parameter_guidance = parameters_guidance,
					pre_tuning_grid={
						"q_EI"  : [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.6],
						"q_IR"  : [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.6]
                                        },
					thres = 15, 
					verbose = True,
					likelihood = lambda: PAL(is_prevalence=False, n_grad_steps = 6000, optimizer = lambda: tf.keras.optimizers.Adam(learning_rate=0.01)))


print(out_2[0])
print(out_2[1].export_final_parameters())


out_3 = epic(Y_change, 
					N = N, 
					Model = SEIR, 
					is_prevalence=False,
					win_size = 7,
					parameter_guidance = parameters_guidance,
					pre_tuning_grid={
						"q_EI"  : [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.6],
						"q_IR"  : [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.6]
                                        },
					thres = 15,
					first_iter = 30,
					verbose = True,
					likelihood = lambda: PAL(is_prevalence=False, n_grad_steps = 6000, optimizer = lambda: tf.keras.optimizers.Adam(learning_rate=0.01)))


print(out_3[0])
print(out_3[1].export_final_parameters())

# parameters_sim = {
#         "p_0E"  : parameters["p_0E"][0],
#         "p_0I"  : 0.0,
#         "p_0R"  : 0.0,
#         "q_SE"  : 0.0,
#         "q_EI"  : parameters["q_EI"][0],
#         "q_IR"  : parameters["q_IR"][0],
#         "gamma" : parameters["gamma"],  # both gamma and
#         "rho"   : parameters["rho"], 
#         "beta"  : True   # beta are changing, so both True
# }

# changing_params_sim = {
# 	"beta"  : parameters["beta"]
# }

# model = SEIR(parameters_guidance = parameters_sim, N = N, change_param_values = changing_params_sim, is_prevalence=False)
    
# # initializing the simulation changepoint tensor
# cpts = tf.expand_dims(change, axis = 0)

# my_likelihood = PAL(is_prevalence=False)

# print(my_likelihood.evaluate(model, Y_change, cpts))

# plt.plot(Y_change[:,0,1,2], color = "red")

# for i in range(10):

# 	X_change_incidence, Y_change_incidence = simulate(
# 		Model = SEIR,
# 		parameters_guidance = parameters_sim,
# 		change_param_values=changing_params_sim,
# 		is_prevalence= False,
# 		cpts=cpts[0],
# 		T = T,
# 		N = N)    
	
# 	plt.plot(Y_change_incidence[:,0,1,2], color = "blue", alpha = 0.1)
# my_cusum_df = pd.DataFrame({"t" : range(139), "y": y[:, 0, 1, 2],  "cusum" : cusum.numpy()})

# {
#   p.ggplot(my_cusum_df, p.aes(x = "t", y = "cusum")) +
#     p.geom_line() + 
#     p.ylim(0, 50)
# }            

# print(change)
# out_params = model.export_final_parameters()
# print("beta est:", out_params['beta'])
# print("gamma est:", out_params['gamma'])
# print("rho est:", out_params['rho'])
# plot_epidemic(Y_change[:, 0, 1, 2], change).show()



# parameters_guidance = {
#   "p_0"    : False,
#   "q"     : 
#       [[0.0, 0.0,     0.0,     0.0],
#   	   [0.0, 0.0, 291/316,     0.0],
#   	   [0.0, 0.0,     0.0, 236/316],
#   	   [0.0, 0.0,     0.0,     0.0]],
#   "rho"    : False,
#   "gamma"  : False,  # both gamma and
#   "beta"   : True   # beta are changing, so both True
# }

# change, model, cusum = epic_single_change(
#                      Y_change, 
#                      N,
#                      Model = SEIR,
#                      is_prevalence=False, 
#                      parameter_guidance = parameters_guidance,
#                      thres = np.Inf,
#                      likelihood = lambda: PAL(is_prevalence=False, n_grad_steps = 800),
#                      verbose=True)


# my_cusum_df = pd.DataFrame({"t" : range(139), "y": y, "z": y, "cusum" : cusum.numpy()})
# my_cusum_df.head(30)

# {
#   p.ggplot(my_cusum_df, p.aes(x = "t", y = "cusum")) +
#     p.geom_line()
# }            


# print(change)
# out_params = model.export_final_parameters()
# print("beta est:", out_params['beta'])
# print("gamma est:", out_params['gamma'])
# print("rho est:", out_params['rho'])
# plot_epidemic(Y_change[:, 0, 1, 2], change).show()



