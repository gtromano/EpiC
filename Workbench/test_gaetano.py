import tensorflow as tf
import tensorflow_probability as tfp
import numpy as np
import sys


sys.path.append('package/EpiC/')
from model import AsymptoticSIR
from simulate import simulate
from likelihoods import PAL
from epic import epic_single_change
from likelihood_computation import grad_optimisation, likelihood_fixed_param, epic_fixed_change


import matplotlib.pyplot as plt


parameters_sim = {
"p_0I"  : 0.01,
"p_0R"  : 0.0,
"q_S"   : 0.0,
"q_I"   : 0.1,
"q_R"   : 0.0,
"gamma" : 0.1,  
"beta"  : True
}

betaTrue = 0.01
betaValue = 0.11

# this bit is just for the changing parameters that do not need to be estimated
# since they're given for the simulation
changing_params_sim = {
'beta'  : [betaTrue, betaTrue + 0.01]
}

alpha, nu = simulate(
Model = AsymptoticSIR,
parameters_guidance = parameters_sim,
change_param_values = changing_params_sim,
cpts = [100],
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

model.params["beta"] = tf.cast(tf.math.log([[betaTrue, betaTrue]]), dtype=tf.float32)
fitted_change = 50
log_likelihoods = PAL().evaluate(model, nu, tf.expand_dims(tf.cast(np.repeat(fitted_change, 1), dtype=tf.int32), axis=1))
Lambda_tm1, Lambda, Mu, Log_Likelihood_Increments = PAL().evaluate_with_output(model, nu, tf.expand_dims(tf.cast(np.repeat(fitted_change, 1), dtype=tf.int32), axis=1))




# exploring optimisation once we add a change
fitting_change_params = {
    'beta'  : [0.2, 0.2]
}
log_likelihood_est,  model_est, loss, params_history = epic_fixed_change(nu, 1, AsymptoticSIR, parameters_sim, np.Inf,  lambda: PAL(n_grad_steps=800))

plt.plot(params_history["beta"][:,0,0 ])
# new model
betaValue = model_est.export_final_parameters()['beta'][0]

parameters_sim = {
"p_0I"  : 0.01,
"p_0R"  : 0.0,
"q_S"   : 0.0,
"q_I"   : 0.1,
"q_R"   : 0.0,
"gamma" : 0.1,  
"beta"  : True
}

model = AsymptoticSIR(parameters_sim, 1, None, is_prevalence=True)
model.init_parallel_parameters(1)

model.params["beta"] = tf.cast(tf.math.log([[betaValue, betaValue]]), dtype=tf.float32)
fitted_change = 50
log_likelihoods0 = PAL().evaluate(model, nu, tf.expand_dims(tf.cast(np.repeat(fitted_change, 1), dtype=tf.int32), axis=1))
Lambda0_tm1, Lambda0, Mu0, Log_Likelihood_Increments0 = PAL().evaluate_with_output(model, nu, tf.expand_dims(tf.cast(np.repeat(fitted_change, 1), dtype=tf.int32), axis=1))


# plt.plot(Lambda[:,0,1], color = "blue",   label = "Lambda")
# plt.plot(Lambda0[:,0,1], color = "red",   label = "Lambda0")
# plt.plot(alpha[-1:,0,1], color = "green",   label = "True Infected")
# plt.show()

# # plot the mu 
# plt.plot(Mu[:,0,1], color = "red",   label = "Mu")
# plt.plot(Mu0[:,0,1], color = "blue",   label = "Mu0")
# plt.plot(nu[:,0,1], color = "orange", label = "Observed Infected")
# plt.show()

total_difference = (tf.reduce_sum(Log_Likelihood_Increments[:,0]) - tf.reduce_sum(Log_Likelihood_Increments0[:,0])).numpy()
print("KL:", total_difference)

print((log_likelihoods - log_likelihoods0)[0].numpy())








# # Create 1D exponential grid
# grid_1d = np.logspace(np.log10(0.01), np.log10(5), 30)

# # Create 2D grid from the 1D grid
# grid1, grid2 = np.meshgrid(grid_1d, grid_1d)

# # Initialize KL with zeros matching the shape of X or Y
# KL = np.zeros_like(grid1)

# # Iterate through the 2D grid
# for i in range(grid1.shape[0]):
#     for j in range(grid2.shape[1]):
#         print(grid1[i,j])
#         print(grid2[i,j])


#         parameters_sim = {
#         "p_0I"  : 0.01,
#         "p_0R"  : 0.0,
#         "q_S"   : 0.0,
#         "q_I"   : 0.1,
#         "q_R"   : 0.0,
#         "gamma" : 0.1,  
#         "beta"  : True
#         }

#         betaTrue = grid1[i,j]
#         betaValue = grid2[i,j]

#         # this bit is just for the changing parameters that do not need to be estimated
#         # since they're given for the simulation
#         changing_params_sim = {
#         'beta'  : [betaTrue, betaTrue]
#         }

#         alpha, nu = simulate(
#         Model = AsymptoticSIR,
#         parameters_guidance = parameters_sim,
#         change_param_values = changing_params_sim,
#         cpts = [100],
#         T = 200,
#         N = 1)

#         # plt.plot(alpha[:,0,0], color = "green", label = "S")
#         # plt.plot(alpha[:,0,1], color = "red", label = "I")
#         # plt.plot(alpha[:,0,2], color = "blue", label = "R") 
#         # plt.xlabel("Time", fontsize=14)
#         # plt.ylabel("Counts", fontsize=14)
#         # plt.legend(fontsize=14) 
#         # plt.show()

#         # # make a new figure and plot the y
#         # plt.plot(nu[:,0,1], color = "orange", label = "Observed Infected")
#         # plt.xlabel("Time", fontsize=14)
#         # plt.ylabel("Counts", fontsize=14)
#         # plt.legend(fontsize=14) 
#         # plt.show()  

#         # true model
#         model = AsymptoticSIR(parameters_sim, 1, None, is_prevalence=True)
#         model.init_parallel_parameters(1)

#         model.params["beta"] = tf.cast(tf.math.log([[betaTrue, betaTrue]]), dtype=tf.float32)
#         fitted_change = 50
#         log_likelihoods = PAL().evaluate(model, nu, tf.expand_dims(tf.cast(np.repeat(fitted_change, 1), dtype=tf.int32), axis=1))
#         Lambda_tm1, Lambda, Mu, Log_Likelihood_Increments = PAL().evaluate_with_output(model, nu, tf.expand_dims(tf.cast(np.repeat(fitted_change, 1), dtype=tf.int32), axis=1))

#         # new model
#         parameters_sim = {
#         "p_0I"  : 0.01,
#         "p_0R"  : 0.0,
#         "q_S"   : 0.0,
#         "q_I"   : 0.1,
#         "q_R"   : 0.0,
#         "gamma" : 0.1,  
#         "beta"  : True
#         }

#         model = AsymptoticSIR(parameters_sim, 1, None, is_prevalence=True)
#         model.init_parallel_parameters(1)

#         model.params["beta"] = tf.cast(tf.math.log([[betaValue, betaValue]]), dtype=tf.float32)
#         fitted_change = 50
#         log_likelihoods0 = PAL().evaluate(model, nu, tf.expand_dims(tf.cast(np.repeat(fitted_change, 1), dtype=tf.int32), axis=1))
#         Lambda0_tm1, Lambda0, Mu0, Log_Likelihood_Increments0 = PAL().evaluate_with_output(model, nu, tf.expand_dims(tf.cast(np.repeat(fitted_change, 1), dtype=tf.int32), axis=1))

#         # plt.plot(Lambda[:,0,1], color = "blue",   label = "Lambda")
#         # plt.plot(Lambda0[:,0,1], color = "red",   label = "Lambda0")
#         # plt.plot(alpha[-1:,0,1], color = "green",   label = "True Infected")
#         # plt.show()

#         # # plot the mu 
#         # plt.plot(Mu[:,0,1], color = "red",   label = "Mu")
#         # plt.plot(Mu0[:,0,1], color = "blue",   label = "Mu0")
#         # plt.plot(nu[:,0,1], color = "orange", label = "Observed Infected")
#         # plt.show()

#         difference = Log_Likelihood_Increments[:,0] - Log_Likelihood_Increments0[:,0]
#         total_difference = tf.reduce_sum(difference).numpy()
#         print("KL:", total_difference)

#         print((log_likelihoods - log_likelihoods0)[0].numpy())

#         KL[i,j] = total_difference

  
# print(KL)

# # np.savetxt("KL_grid.csv", KL, delimiter=",")

# plt.figure(figsize=(8, 6))
# contour = plt.contourf(grid1, grid2, KL, levels=50, cmap='viridis')
# plt.colorbar(contour, label='KL Value')
# plt.xlabel('Beta True')
# plt.ylabel('Beta0')
# plt.title('KL')
# plt.xscale('log')
# plt.yscale('log')
# plt.tight_layout()
# plt.show()

# index = 29
# plt.plot(grid2[:,index], KL[:, index], marker='o')
# plt.xscale('log')
# plt.xlabel('Beta0 (log scale)', fontsize=14)
# plt.ylabel('KL Divergence', fontsize=14)
# plt.title(f"Beta True: {grid1[index,index]:.4g}", fontsize=16)
# plt.grid(True)
# plt.show()  