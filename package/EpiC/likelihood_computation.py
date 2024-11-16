import tensorflow as tf
import numpy as np

from model import SIR
from simulate import *
from utils import *
from likelihoods import PAL

@tf.function(jit_compile=True, reduce_retracing=True)
def likelihood_fixed_param(y, N, Model, parameter_guidance, change_param_values, cpts, likelihood, verbose=False):

    for key, value in parameter_guidance.items():
        if isinstance(value, bool) and value is False:
            print(f"Warning: Found False value for key '{key}'. Converting to True.")
            parameter_guidance[key] = True
        
        if isinstance(value, bool) and value is True:
            if len(change_param_values[key]) != len(cpts) + 1:
                raise KeyError("Length of the parameter values for the changing parameter is not equal to the length of the segments (cpts + 1).")

    model = Model(parameters_guidance = parameter_guidance, N = N, change_param_values = change_param_values)
    
    # initializing the simulation changepoint tensor
    cpts = tf.convert_to_tensor(np.array([cpts]), dtype = tf.int32)

    my_likelihood = likelihood()

    return my_likelihood.evaluate(model, y, cpts)


def grad_optimisation(y, N, Model, parameter_guidance, change_param_values, cpts, likelihood, verbose=False):
     
	model = Model(parameters_guidance = parameter_guidance, N = N, change_param_values = change_param_values)

	# initializing the simulation changepoint tensor
	cpts = tf.convert_to_tensor(np.array([cpts]), dtype = tf.int32)

	my_likelihood = likelihood()
     
	# init of a new optimizer
	optimizer = my_likelihood.optimizer()

	keys_for_gradient = model.change_par_keys + model.statio_par_keys

	for key in change_param_values.keys():
		if key == "beta" or key == "gamma":
			model.params[key] = tf.math.log(tf.convert_to_tensor([change_param_values[key]], dtype = tf.float32))
		elif key == "q_S" or key == "q_I" or key == "q_R":
			model.params[key] = logit(tf.convert_to_tensor([[change_param_values[key]]], dtype = tf.float32))
		elif key == "p_0I" or key == "p_0R":
			model.params[key] = logit(tf.convert_to_tensor([[change_param_values[key]]], dtype = tf.float32))

	for key in keys_for_gradient:
		model.params[key] = tf.Variable(model.params[key])

	loss_history = []
	param_history = {}
	for key in keys_for_gradient:
		param_history[key] = []
		
	gradients_history = {}
	for key in keys_for_gradient:
		gradients_history[key] = []

	# for iteration in range(my_likelihood.n_grad_steps):
	early_stop = False
	iteration  = 0
	while ((iteration<my_likelihood.n_grad_steps) and (early_stop==False)):
		
		loss, gradients = my_likelihood.compute_gradient(model, y, cpts)
		loss_history.append(loss.numpy())

		# param_list = [model.params[key].numpy() for key in keys_for_gradient]
		# for i in range(len(param_list)):
		# 	if len(np.shape(param_list[i]))==1:
		# 		param_list[i] = np.expand_dims(param_list[i], axis = -1)

		# param_history.append(np.concatenate(param_list, axis = -1))

		for i in range(len(keys_for_gradient)):
			param_history[keys_for_gradient[i]].append(model.params[keys_for_gradient[i]].numpy())
			gradients_history[keys_for_gradient[i]].append(gradients[i])
		
		# gradients_history.append(gradients)
	
		optimizer.apply_gradients(zip(gradients, [model.params[key] for key in keys_for_gradient]))

		gradients_stacked = tf.concat([gradients[i] if len(tf.shape(gradients[i]))>1 else tf.expand_dims(gradients[i], axis = -1) for i in range(len(gradients))], axis = -1)
		gradients_L2_norm = tf.math.sqrt(tf.reduce_sum(tf.math.pow(gradients_stacked, 2), axis = -1))

		if iteration>10:
			is_gradient_low = tf.reduce_all(gradients_L2_norm<my_likelihood.grad_threshold)
			is_loss_stable = tf.reduce_all(tf.math.abs(loss_history[iteration]-loss_history[iteration-1])<my_likelihood.loss_threshold)
			early_stop = (is_gradient_low and is_loss_stable)
                
		iteration = iteration + 1

	return loss_history, param_history, gradients_history



if __name__ == "__main__":
	from model import SIR
	from likelihoods import PAL
	from simulate import simulate
	from utils import plot_epidemic
	from epic import epic, epic_single_change
	from imports_for_r import convert_infected_to_matrix
	from likelihood_computation import grad_optimisation, likelihood_fixed_param
	import tensorflow as tf
	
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

	changing_params_sim = {
	"beta"  : [0.2, 0.2]
	}

	pop_size = 1e7

	X_change, Y_change = simulate(
	Model = SIR,
	parameters_guidance = parameters_sim,
	change_param_values=changing_params_sim,
	cpts=[199],
	T = 200,
	N = pop_size)

	print(likelihood_fixed_param(Y_change, pop_size, SIR, parameters_sim, changing_params_sim, [199], PAL, verbose=False))
    
	parameters_guidance = {
	"p_0I"  : 0.01,
	"p_0R"  : 0.0,
	"q_S"   : 0.0,
	"q_I"   : False,
	"q_R"   : 0.0,
	"gamma" : False, 
	"beta"  : True 
	}

	starting_values = { 
		"q_I"   : 0.05,
		"beta"  : [1/np.e, 1/np.e],
		"gamma" : 1/np.e
	}


	loss_history, param_history, gradients_history = grad_optimisation(Y_change,
										pop_size,
										SIR,
										parameters_guidance,
										starting_values,
										[199],
										likelihood = lambda: PAL(optimizer = lambda: tf.keras.optimizers.Adam(learning_rate=0.5), 
				   						n_grad_steps = 3000),
										verbose=False)

	parameters_optim = {}
	for key in param_history.keys():
		parameters_optim[key] = param_history[key][-1]

	model = SIR(parameters_guidance, pop_size, None, is_prevalence=True)
	model.params = parameters_optim

	parameters_optim_export = model.export_final_parameters()

	parameters_optim = {
	"p_0I"  : 0.01,
	"p_0R"  : 0.0,
	"q_S"   : 0.0,
	"q_I"   : parameters_optim_export["q_I"][0,0],
	"q_R"   : 0.0,
	"gamma" : parameters_optim_export["gamma"][0], 
	"beta"  : True 
	}

	changing_params_optim = {
	"beta"  : parameters_optim_export["beta"][0]
	}

	print(likelihood_fixed_param(Y_change, pop_size, SIR, parameters_optim, changing_params_optim, [199], PAL, verbose=False))

	plt.plot(np.stack(loss_history))

	for key in starting_values.keys():

		if key == "q_I":
			scale_func = tf.math.sigmoid
		else:
			scale_func = tf.exp

		if len(tf.shape(param_history[key][0]))>1:

			for i in range(len(param_history[key][0][0])):
				plt.plot(scale_func(np.stack(param_history[key])[0:,0,i]), label = key)
		
		else:
			plt.plot(scale_func(np.stack(param_history[key])[0:,0]), label = key)

	plt.legend()

	# plt.plot(np.stack([gradients_history[i][0][0, 0] for i in np.arange(0, 3000)]), color = "orange")
	# plt.plot(np.stack([gradients_history[i][1][0] for i in np.arange(0, 3000)]), color = "darkgreen")

	# plt.show()    

#     plt.plot(Y_change[:,0,1], color = "red")
#     plt.show()

#     log_likelihood_nochange = likelihood_fixed_param(Y_change, 10000, SIR, parameters_sim, changing_params_sim, [30], likelihood = lambda: PAL(n_grad_steps = 500), verbose=False)

# grid_size = 20
# beta_array = np.linspace(0.01, 1, grid_size)
# log_likelihood_list = []
# for i in range(grid_size):

# 	parameters_sim = {
# 		"p_0"    : [0.99, 0.01, 0.0],
# 		"q"     : [0.0, 0.1, 0.0],
# 		"gamma" : 0.1,  # both gamma and 
# 		"beta"  : True   # beta are changing, so both True
# 	}

# 	changing_params_sim = {
# 		"beta"  : [0.2, beta_array[i]]
# 	}

# 	log_likelihood_nochange = likelihood_fixed_param(Y_change, 10000, SIR, parameters_sim, changing_params_sim, [150], likelihood = lambda: PAL(n_grad_steps = 500), verbose=False)
# 	log_likelihood_list.append(log_likelihood_nochange)

# plt.plot(beta_array, tf.stack(log_likelihood_list))


    # TODO check gamma quickly and then move to p_0 and q	
#     parameters_sim = {
#      	"p_0"    : [0.99, 0.01, 0.0],
# 	"q"     : [0.0, 0.1, 0.0],
# 	"gamma" : 0.1,  # both gamma and 
# 	"beta"  : True   # beta are changing, so both True     
#      }

#     changing_params_sim = {
# 	"beta"  : [0.01, 10]
#      }

#     loss_history, param_history = grad_optimisation(Y_change, 10000, SIR, parameters_sim, changing_params_sim, [150], likelihood = lambda: PAL(optimizer = lambda: tf.keras.optimizers.SGD(learning_rate=0.0001), n_grad_steps = 500), verbose=False)

#     print("hello")

#     plt.plot(np.stack(loss_history))

#     plt.plot(np.exp(np.stack(param_history)[0:,0,0,0]))
#     plt.plot(np.exp(np.stack(param_history)[0:,0,0,1]))

	
#     parameters_sim = {
#      	"p_0"    : [0.99, 0.01, 0.0],
# 	"q"     : [0.0, 0.1, 0.0],
# 	"gamma" : True,  # both gamma and 
# 	"beta"  : True   # beta are changing, so both True     
#      }

#     changing_params_sim = {
# 	"beta"  : [0.01, 1],
# 	"gamma": [0.05, 1]
#      }

#     loss_history, param_history = grad_optimisation(Y_change, 10000, SIR, parameters_sim, changing_params_sim, [150], likelihood = lambda: PAL(n_grad_steps = 500), verbose=False)

#     print("hello")

#     plt.plot(np.stack(loss_history))

#     plt.plot(np.exp(np.stack(param_history)[0:,0,0]), color = "red")
#     plt.plot(np.exp(np.stack(param_history)[0:,0,1]), color = "orange")

#     plt.plot(np.exp(np.stack(param_history)[0:,0,2]), color = "blue")
#     plt.plot(np.exp(np.stack(param_history)[0:,0,3]), color = "green")

#     # change in beta and gamma
#     parameters_sim_incidence = {
#         "p_0"    : [0.99, 0.01, 0.0],
#         "q"     : [[0.0, 0.1, 0.0],
#                    [0.0, 0.0, 0.9],
#            	   [0.0, 0.0, 0.0],],
#         "gamma" : True,  # both gamma and 
#         "beta"  : True   # beta are changing, so both True
#     }

    
             


