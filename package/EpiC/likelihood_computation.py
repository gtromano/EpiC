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
		elif key == "q":
			model.params[key] = logit(tf.convert_to_tensor([change_param_values[key]], dtype = tf.float32))
		elif key == "p_0":
			if np.sum(change_param_values[key]) != 1:
				raise KeyError("'p' vector needs to sum to 1")
			model.params[key] = model(tf.convert_to_tensor([change_param_values[key]], dtype = tf.float32))

	for key in keys_for_gradient:
		model.params[key] = tf.Variable(model.params[key])

	loss_history = []
	param_history = []
	gradients_history = []

	for iteration in range(my_likelihood.n_grad_steps):
		
		loss, gradients = my_likelihood.compute_gradient(model, y, cpts)
		loss_history.append(loss.numpy())

		param_list = [model.params[key].numpy() for key in keys_for_gradient]
		for i in range(len(param_list)):
			if len(np.shape(param_list[i]))==1:
				param_list[i] = np.expand_dims(param_list[i], axis = -1)

		param_history.append(np.concatenate(param_list, axis = -1))
		
		gradients_history.append(gradients)
	
		optimizer.apply_gradients(zip(gradients, [model.params[key] for key in keys_for_gradient]))


	return loss_history, param_history, gradients_history



if __name__ == "__main__":
    
    import matplotlib.pyplot as plt

    parameters_sim = {
        "p_0"    : [0.99, 0.01, 0.0],
        "q"     : [0.0, 0.1, 0.0],
        "gamma" : 0.1,  # both gamma and 
        "beta"  : 0.2   # beta are changing, so both True
    }

    changing_params_sim = {
        
    }

    X_change, Y_change = simulate(
        Model = SIR,
        parameters_guidance = parameters_sim,
        change_param_values=changing_params_sim,
        cpts=[30, 100],
        T = 200,
        N = 10000)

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

	
    parameters_sim = {
     	"p_0"    : [0.99, 0.01, 0.0],
	"q"     : [0.0, 0.1, 0.0],
	"gamma" : True,  # both gamma and 
	"beta"  : True   # beta are changing, so both True     
     }

    changing_params_sim = {
	"beta"  : [0.01, 1],
	"gamma": [0.05, 1]
     }

    loss_history, param_history = grad_optimisation(Y_change, 10000, SIR, parameters_sim, changing_params_sim, [150], likelihood = lambda: PAL(n_grad_steps = 500), verbose=False)

    print("hello")

    plt.plot(np.stack(loss_history))

    plt.plot(np.exp(np.stack(param_history)[0:,0,0]), color = "red")
    plt.plot(np.exp(np.stack(param_history)[0:,0,1]), color = "orange")

    plt.plot(np.exp(np.stack(param_history)[0:,0,2]), color = "blue")
    plt.plot(np.exp(np.stack(param_history)[0:,0,3]), color = "green")

#     # change in beta and gamma
#     parameters_sim_incidence = {
#         "p_0"    : [0.99, 0.01, 0.0],
#         "q"     : [[0.0, 0.1, 0.0],
#                    [0.0, 0.0, 0.9],
#            	   [0.0, 0.0, 0.0],],
#         "gamma" : True,  # both gamma and 
#         "beta"  : True   # beta are changing, so both True
#     }

    
             


