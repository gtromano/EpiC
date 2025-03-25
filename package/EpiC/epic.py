import itertools
import tensorflow as tf
import tensorflow_probability as tfp  # Import TensorFlow Probability
import warnings  # Import warnings module

from utils import *


def GLR(tau_candidate, y_rw, likelihood, model):

    my_optim = likelihood()

    loss, params_history = my_optim.optimise_params(model, y_rw, tau_candidate)

    log_likelihoods = my_optim.evaluate(model, y_rw, tau_candidate)
  
    cusum = -log_likelihoods[-1] + log_likelihoods
    

    # Example usage within a TensorFlow context
    if tf.reduce_min(cusum) < -1:
        truncated = tf.where(cusum < 0, cusum, 0)
        differences = tf.experimental.numpy.diff(truncated)

        # Calculate the 50th percentile (median) of differences
        median_diff = tfp.stats.percentile(differences, 50.0, interpolation='linear')

        if tf.not_equal(median_diff, 0):  # Check if the median is not zero
            warnings.warn(
                "Please check cusum values as it seems the algorithm has not converged yet. Try increasing gradient steps or learning rate.",
                UserWarning
            )
        else:
            warnings.warn(
                "Please check cusum values. If you observe spikes, please reduce learning rate. If you observe some negative values, followed by some really large positive values, try increase gradient steps or tune learning rate.",
                UserWarning
            )

    # last one is the no-change cost
    return cusum, loss, params_history, log_likelihoods


def epic(y, N, Model, parameter_guidance, thres, win_size, likelihood, is_prevalence=True, first_iter=None, stop_at_first_change=False, verbose=False):

    if first_iter is None:
        first_iter = win_size

    T = tf.shape(y)[0]

    tau  = []

    model = Model(parameter_guidance, N, None, is_prevalence=is_prevalence)

    left_window = 0
    right_window = min(first_iter, T)

    while right_window <= T:

        if verbose:
            print("Time step analysed:" , right_window)

        length_window = right_window - left_window

        # setting params to run in parallel over as many epidemics as the length of the window
        # TODO: check if we need to add any difference in case we do not detect a change (this was not in the previous version either)
        model.init_parallel_parameters(length_window)

        if len(tau) == 0:
            
        
            # here we find the first change
            tau_candidate = tf.expand_dims(tf.cast(tf.linspace(1, length_window, length_window), dtype = tf.int32), axis =1)

        else:
            # here we find the next
            tau_candidate = tf.concat((tf.expand_dims(tau, axis = 0)*tf.ones((length_window, 1), dtype = tf.int32),  
                                       tf.expand_dims(tf.cast(tf.linspace(left_window + 1, right_window, length_window), dtype = tf.int32), axis =1)), axis = 1)

        cusum, loss, params_history, log_likelihoods = GLR(tau_candidate, y[0:(right_window),...], likelihood, model)

        index_hat = tf.math.argmax(cusum)
        tau_star  = tau_candidate[index_hat,:]
        Q         = cusum[index_hat]

        if verbose:
            print("Statistic:" , Q)

        if Q > thres:
            
            if verbose:
                print("Time step analysed:" , right_window)
                print("Detected a change with :", Q)
                print("and:", tau_star)
            
            tau  = tau_star
            model.accept_change(index_hat) 
            left_window   = tau[-1]
            right_window  = min(tau[-1] + win_size, T)

            if stop_at_first_change:
                return tau, model, right_window # returning the right window to get the iteration

        else:
            if right_window == T:
                model.final_estimation(length_window - 1)
                return tau, model

            model.reject_change(index_hat)
            right_window = min(right_window + win_size, T)
        
#    model.init_final_estimation()
#    cusum = GLR([tau], y, likelihood, model)            
    return tau, model


def epic_single_change(y, N, Model, parameter_guidance, thres, likelihood, is_prevalence=True, verbose=False, pre_tuning_grid="model_defaults"):

    T = tf.shape(y)[0]

    # TODO think about a condition to check for an epidemic that is not interesting


    if pre_tuning_grid is not None:
        alternative_inits = pre_tuning2(y, N = N, Model = Model,
                                parameter_guidance = parameter_guidance,
                                param_grid = pre_tuning_grid,
                                likelihood = likelihood)
    
        Model = lambda *args, **kwargs: Model(*args, **kwargs, optimisation_parameters_inits = alternative_inits)

    model = Model(parameter_guidance, N, None, is_prevalence=is_prevalence)

    # setting params to run in parallel over the epidemic time
    model.init_parallel_parameters(T)

    tau_candidate = tf.expand_dims(tf.cast(tf.linspace(1, T, T), dtype = tf.int32), axis =1)

    cusum, loss, params_history, log_likelihoods = GLR(tau_candidate, y, likelihood, model)

    index_hat = tf.math.argmax(cusum)
    tau_star  = tau_candidate[index_hat,:]
    Q         = cusum[index_hat]

    if Q > thres:
        tau  = tau_star
        model.accept_change(index_hat) 
        model.final_estimation(0)

    else:
        tau = []
        model.final_estimation(T-1)
              
    return tau, model, cusum, loss, params_history, log_likelihoods



def pre_tuning(y, N, Model, parameter_guidance, param_grid, likelihood, is_prevalence=True, verbose=False):
    """
    Generalized pre-tuning function for parameter selection over a grid search.
    
    Args:
        y: Observed data
        N: Population size or other model parameter
        Model: Epidemiological model class
        parameter_guidance: Dictionary of initial parameter values
        param_grid: Dictionary with parameter names as keys and lists of values to search over
        likelihood: Function to compute likelihood
        is_prevalence: Boolean flag
        verbose: Whether to print progress
    
    Returns:
        new_inits: Dictionary with best parameter values
    """
    T = tf.shape(y)[0]
    param_to_optim = parameter_guidance.copy()
    
    # Set all changing parameters to False initially
    for key in param_to_optim:
        if param_to_optim[key]:
            param_to_optim[key] = False
    
    max_ll = -tf.experimental.numpy.inf
    best_model = None
    
    # Generate all combinations of parameter values
    param_names = list(param_grid.keys())
    param_combinations = list(itertools.product(*param_grid.values()))
    
    for values in param_combinations:
        for key, val in zip(param_names, values):
            param_to_optim[key] = val
        
        model = Model(param_to_optim, N, None, is_prevalence=is_prevalence)
        model.init_parallel_parameters(1)
        
        tau_candidate = tf.expand_dims(tf.cast([200], dtype=tf.int32), axis=1)
        cusum, loss, params_history, log_likelihoods = GLR(tau_candidate, y, likelihood, model)
        
        if log_likelihoods.numpy()[0] > max_ll:
            max_ll = log_likelihoods.numpy()[0]
            best_model = model
    
    new_inits = best_model.export_final_parameters()
    for key, param in new_inits.items():
        new_inits[key] = param[0]
    
    return new_inits


def pre_tuning2(y, N, Model, parameter_guidance, param_grid, likelihood, is_prevalence=True, verbose=False):
    """
    Generalized pre-tuning function for parameter selection over a grid search.
    
    Args:
        y: Observed data
        N: Population size or other model parameter
        Model: Epidemiological model class
        parameter_guidance: Dictionary of initial parameter values
        param_grid: Dictionary with parameter names as keys and lists of values to search over
        likelihood: Function to compute likelihood
        is_prevalence: Boolean flag
        verbose: Whether to print progress
    
    Returns:
        new_inits: Dictionary with best parameter values
    """
    T = tf.shape(y)[0]

    param_grid, param_to_optim = Model.init_tuning_procedure(grid = param_grid, parameter_guidance = parameter_guidance)

    # Generate all combinations of parameter values
    param_names = list(param_grid.keys())
    param_combinations = list(itertools.product(*param_grid.values()))



    # max_ll = -tf.experimental.numpy.inf
    # best_model = None

    num_candidates = len(param_combinations)
    
    # Instantiate the model. Use the grid dimension (num_candidates) as the parallelisation window.
    model = Model(param_combinations, N, None, is_prevalence=is_prevalence)
    model.init_parallel_parameters(num_candidates)
    

    model.params['q_I'] = logit(tf.convert_to_tensor([0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1, 0.12, 0.14, 0.16, 0.18, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6], dtype = tf.float32))

    tau_candidate = tf.expand_dims(tf.cast(np.repeat(T, num_candidates), dtype=tf.int32), axis=1)

    my_optim = likelihood()
    my_optim.n_grad_steps = 200 #TODO: change this to handle different optimisers

    loss, params_history = my_optim.optimise_params(model, y, tau_candidate)

    log_likelihoods = my_optim.evaluate(model, y, tau_candidate)

        # Find the index of the candidate with the highest log likelihood.
    # tf.argmax returns a tensor; we use .numpy() to extract the value.
    best_idx = int(tf.argmax(log_likelihoods, axis=0).numpy()[0])
    
    # Export the final parameters from the model.
    final_params = model.export_final_parameters()
    new_inits = {}
    # For each parameter, extract the value corresponding to the best candidate.
    for key, param in final_params.items():
        new_inits[key] = param[best_idx]

    

    
    # new_inits = best_model.export_final_parameters()
    # for key, param in new_inits.items():
    #     new_inits[key] = param[0]
    
    return final_params


def pre_tuning3(y, N, Model, parameter_guidance, param_grid, likelihood, is_prevalence=True, verbose=False):
    """
    Generalized pre-tuning function for parameter selection over a grid search with parallelisation in TensorFlow.
    
    Args:
        y: Observed data
        N: Population size or other model parameter
        Model: Epidemiological model class
        parameter_guidance: Dictionary of initial parameter values; keys with a True value indicate that parameter is being tuned.
        param_grid: Dictionary with parameter names as keys and lists of values to search over.
        likelihood: Function to compute likelihood (which returns an optimiser instance with .optimise_params and .evaluate methods).
        is_prevalence: Boolean flag
        verbose: Whether to print progress
    
    Returns:
        new_inits: Dictionary with the best parameter values (from the grid candidate with highest likelihood).
    """
    import numpy as np

    # Number of time steps (not directly used for grid size, but may be required by your model)
    T = tf.shape(y)[0]
    
    # Copy parameter guidance and set all tunable parameters to a default value (here 0.0) 
    # so that they can later be overwritten by the grid candidates.
    param_to_optim = parameter_guidance.copy()
    for key in param_to_optim:
        if param_to_optim[key]:
            param_to_optim[key] = 0.0

    # Generate the full grid of candidate combinations.
    # This produces a list of tuples, each containing a candidate value for each parameter in param_grid.
    param_names = list(param_grid.keys())
    param_combinations = list(itertools.product(*[param_grid[k] for k in param_names]))
    num_candidates = len(param_combinations)
    
    # Instantiate the model. Use the grid dimension (num_candidates) as the parallelisation window.
    model = Model(param_to_optim, N, None, is_prevalence=is_prevalence)
    model.init_parallel_parameters(num_candidates)
    
    # For each parameter in the grid, update the model's parameter tensor with all candidate values.
    # Here we assume that a transformation (e.g. logit) is needed for the candidate values.
    # If a parameter does not need transformation, you may omit the call to logit.
    # Note: Ensure that the candidate values for each parameter are compatible (e.g., float) with the transformation.
    def logit(x):
        # Use a numerically safe version of logit; you can adjust epsilon as needed.
        epsilon = 1e-7
        x = tf.clip_by_value(x, epsilon, 1 - epsilon)
        return tf.math.log(x / (1 - x))
    
    # Convert the list of candidate tuples into a NumPy array for easy slicing.
    # The resulting shape is (num_candidates, num_parameters).
    candidates_np = np.array(param_combinations, dtype=np.float32)
    for i, key in enumerate(param_names):
        # Extract the candidate values for this parameter (shape: (num_candidates,))
        candidate_values = candidates_np[:, i]
        candidate_tensor = tf.convert_to_tensor(candidate_values, dtype=tf.float32)
        # Apply transformation if desired; here we use logit as in your draft.
        model.params[key] = logit(candidate_tensor)
    
    # For parameters that are not being tuned via the grid (or not in param_grid),
    # their values in model.params remain as set in the model initialization.
    
    # Create the candidate-specific tau vector.
    tau_candidate = tf.expand_dims(tf.cast(np.repeat(200, num_candidates), dtype=tf.int32), axis=1)
    
    # Instantiate the optimizer (or likelihood object) and perform optimization in parallel.
    my_optim = likelihood()
    my_optim.n_grad_steps = 200

    loss, params_history = my_optim.optimise_params(model, y, tau_candidate)
    log_likelihoods = my_optim.evaluate(model, y, tau_candidate)
    
    # Find the index of the candidate with the highest log likelihood.
    # tf.argmax returns a tensor; we use .numpy() to extract the value.
    best_idx = int(tf.argmax(log_likelihoods, axis=0).numpy()[0])
    
    # Export the final parameters from the model.
    final_params = model.export_final_parameters()
    new_inits = {}
    # For each parameter, extract the value corresponding to the best candidate.
    for key, param in final_params.items():
        new_inits[key] = param[best_idx]
    
    return new_inits


if __name__ == "__main__":

	from model import SIR, SEIR
	from likelihoods import PAL

	import numpy as np
	import plotnine as p
	import matplotlib.pyplot as plt
	from simulate import simulate
	from utils import plot_epidemic

	### SIR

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
	"beta"  : [0.2, 0.1]
	}

	pop_size = 1e6

	X_change, Y_change = simulate(
				Model = SIR,
				parameters_guidance = parameters_sim,
				change_param_values = changing_params_sim,
				cpts=[30],
				T = 200,
				N = pop_size)

	parameters_guidance = {
	"p_0I"  : 0.01,
	"p_0R"  : 0.0,
	"q_S"   : 0.0,
	"q_I"   : False,
	"q_R"   : 0.0,
	"gamma" : False,
	"beta"  : True   # beta are changing, so both True
	}
    
	# plt.plot(X_change[:,0,0], color = "green", label = "S")
	# plt.plot(X_change[:,0,1], color = "red",   label = "I")
	# plt.plot(X_change[:,0,2], color = "blue",  label = "R")
	# plt.legend()
	# plt.show()

	# # TODO ensure that when we run epic we are considering a non trivial epidemic (it did not die out)
	# change, model, cus, loss, log_likelihoods = epic_single_change(Y_change, 
	# 					N = pop_size, 
	# 					Model = SIR, 
	# 					parameter_guidance = parameters_guidance, 
	# 					thres = 20, 
	# 					likelihood = lambda: PAL(optimizer = lambda: tf.keras.optimizers.Adam(learning_rate=0.1)))


	# out_params = model.export_final_parameters()
    
	# for key in out_params.keys():
	# 	print("We have "+key+" to "+str(out_params[key]))

	plt.plot(X_change[:,0,0], color = "green", label = "S")
	plt.plot(X_change[:,0,1], color = "red",   label = "I")
	plt.plot(X_change[:,0,2], color = "blue",  label = "R")
	plt.legend()
	plt.show()

	# TODO ensure that when we run epic we are considering a non trivial epidemic (it did not die out)
	change, model, cus, loss, log_likelihoods = pre_tuning(Y_change, 
						N = pop_size, 
						Model = SIR, 
						parameter_guidance = parameters_guidance, 
                        qi = [0.01, 0.05, 0.1, 0.5],
						likelihood = lambda: PAL(optimizer = lambda: tf.keras.optimizers.Adam(learning_rate=0.01), n_grad_steps=300))


	out_params = model.export_final_parameters()
    
	for key in out_params.keys():
		print("We have "+key+" to "+str(out_params[key]))    
    
#     change, model, stopping_t = epic(Y_change, 
#                                      N =100000,
#                                      Model = SIR, 
#                                      parameter_guidance = parameters_guidance, 
#                                      thres = 25, win_size=1, likelihood = lambda: PAL(n_grad_steps = 500),
#                                      first_iter=44, verbose=True, stop_at_first_change=True)

#    change, model = epic_sequential_experimental(Y_change, N =100000, pruning=True, Model = SIR, parameter_guidance = parameters_guidance, thres = 25, win_size=10, likelihood = lambda: PAL(n_grad_steps = 1000),verbose=True)


#     # change in beta and gamma
#     parameters_sim = {
#         "p_0I"  : 0.01,
#         "p_0R"  : 0.01,
#         "q_SI"  : 0.1,
# 	  "q_IR"  : 0.1,
#         "gamma" : True,  # both gamma and 
#         "beta"  : True   # beta are changing, so both True
#     }

#     # this bit is just for the changing parameters that do not need to be estimated
#     # since they're given for the simulation
#     changing_params_sim = {
#         'gamma' : [0.1, 0.15, .1],
#         'beta'  : [0.15, 0.05, 0.5]
#     }

#     X_change, Y_change = simulate(
#         Model = SIR,
#         parameters_guidance = parameters_sim,
#         change_param_values=changing_params_sim,
#         is_prevalence= False,
#         cpts=[45, 100],
#         T = 200,
#         N = 100000)
 
#     # first test run of epic

#     parameters_guidance = {
#         "p_0I"  : False,
#         "p_0R"  : False,
#         "q_SI"  : False,
# 	  "q_IR"  : False,
#         "gamma" : True, 
#         "beta"  : True 
#     }

#     change, model = epic(Y_change, 
#                          N =100000, 
#              		 Model = SIR, is_prevalence = False, 
#              		 parameter_guidance = parameters_guidance, 
#              		 thres = 25, win_size=80, likelihood = lambda: PAL(is_prevalence=False, n_grad_steps = 2000),
#                          verbose=True)

#     print(change)
#     out_params = model.export_final_parameters()
#     print("beta est:", out_params['beta'])
#     print("gamma est:", out_params['gamma'])
#     plot_epidemic(Y_change[:, 0, 0, 1], change).show()


#     ### SEIR CHANGE IN GAMMA AND BETA #### 2 changes

#     # change in beta and gamma
#     parameters_sim = {
#         "p_0I"  : 0.05,
#         "p_0R"  : 0.02,
#         "q_SE"  : 0.01,
#         "q_EI"  : 0.2,
#         "q_IR"  : 0.1,
#         "gamma" : True,  # both gamma and
#         "rho"   : 0.2, 
#         "beta"  : True   # beta are changing, so both True
#     }

#     # this bit is just for the changing parameters that do not need to be estimated
#     # since they're given for the simulation
#     changing_params_sim = {
#         'gamma' : [0.1, 0.15, .1],
#         'beta'  : [0.15, 0.05, 0.5]
#     }

#     X_change, Y_change = simulate(
#         Model = SEIR,
#         parameters_guidance = parameters_sim,
#         change_param_values=changing_params_sim,
#         is_prevalence= False,
#         cpts=[45, 100],
#         T = 200,
#         N = 100000)
 
#     # first test run of epic

#     parameters_guidance = {
#         "p_0I"  : False,
#         "p_0R"  : False,
#         "q_SE"  : False,
#         "q_EI"  : False,
#         "q_IR"  : False,
#         "gamma" : True,  # both gamma and
#         "rho"   : False, 
#         "beta"  : True   # beta are changing, so both True
#     }

#     change, model = epic(Y_change, 
#                          N =100000, 
#              		 Model = SEIR, is_prevalence = False, 
#              		 parameter_guidance = parameters_guidance, 
#              		 thres = 25, win_size=80, likelihood = lambda: PAL(is_prevalence=False, n_grad_steps = 2000),
#                          verbose=True)

#     print(change)
#     out_params = model.export_final_parameters()
#     print("beta est:", out_params['beta'])
#     print("gamma est:", out_params['gamma'])
#     plot_epidemic(Y_change[:, 0, 0, 1], change).show()
