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

def epic(y, N, Model, parameter_guidance, thres, likelihood, 
         is_prevalence=True, pre_tuning_grid="model_defaults", 
         method="rolling", win_size=None, first_iter=None, 
         stop_at_first_change=False, verbose=False):
    """
    General EPIC function wrapper for change-point detection.

    Parameters:
    - method: "rolling" (default) or "bin_seg"
    - win_size: Required if method == "rolling"
    """

    if method == "rolling":
        if win_size is None:
            raise ValueError("win_size must be specified for the rolling method.")

        return epic_rolling_window(
            y=y,
            N=N,
            Model=Model,
            parameter_guidance=parameter_guidance,
            thres=thres,
            win_size=win_size,
            likelihood=likelihood,
            is_prevalence=is_prevalence,
            pre_tuning_grid=pre_tuning_grid,
            first_iter=first_iter,
            stop_at_first_change=stop_at_first_change,
            verbose=verbose
        )

    elif method == "bin_seg":
        if win_size is not None:
            raise ValueError("win_size should not be specified for the binary segmentation method.")

        return epic_bin_seg(
            y=y,
            N=N,
            Model=Model,
            parameter_guidance=parameter_guidance,
            thres=thres,
            likelihood=likelihood,
            is_prevalence=is_prevalence,
            pre_tuning_grid=pre_tuning_grid,
            stop_at_first_change=stop_at_first_change,
            verbose=verbose
        )

    else:
        raise ValueError(f"Unknown method '{method}'. Choose 'rolling' or 'bin_seg'.")


def epic_rolling_window(y, N, Model, parameter_guidance, thres, win_size, likelihood, is_prevalence=True, pre_tuning_grid="model_defaults", first_iter=None, stop_at_first_change=False, verbose=False):

    if first_iter is None:
        first_iter = win_size

    T = tf.shape(y)[0]

    if pre_tuning_grid is not None:
        alternative_inits = pre_tuning(y, N = N, Model = Model,
                                parameter_guidance = parameter_guidance,
                                param_grid = pre_tuning_grid,
                                likelihood = likelihood,
                		is_prevalence = is_prevalence)
    
        ModelWithInits = lambda *args, **kwargs: Model(*args, **kwargs, optimisation_parameters_inits = alternative_inits)
    else:
        ModelWithInits = Model

    model = ModelWithInits(parameter_guidance, N, None, is_prevalence=is_prevalence)

    tau  = []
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
            print("Statistic:" , Q.numpy())

        if Q > thres:
            
            if verbose:
                print("Time step analysed:" , right_window)
                print("Detected a change with :", Q.numpy())
                print("and:", tau_star.numpy())
            
            tau  = tau_star
            model.accept_change(index_hat) 
            left_window   = tau[-1]
            right_window  = min(tau[-1] + win_size, T)
            
            if verbose:
                print("Parameters:", model.export_final_parameters())

            if stop_at_first_change:
                return tau, model, right_window # returning the right window to get the iteration

        else:
            if right_window == T:
                model.final_estimation(length_window - 1)
                return tau, model, log_likelihoods

            model.reject_change(index_hat)
            right_window = min(right_window + win_size, T)
        
#    model.init_final_estimation()
#    cusum = GLR([tau], y, likelihood, model)            
    return tau, model, tf.math.max(log_likelihoods)



def epic_bin_seg(y, N, Model, parameter_guidance, thres, likelihood, is_prevalence=True, pre_tuning_grid="model_defaults", stop_at_first_change=False, verbose=False):


    T = tf.shape(y)[0]

    if pre_tuning_grid is not None:
        alternative_inits = pre_tuning(y, N = N, Model = Model,
                                parameter_guidance = parameter_guidance,
                                param_grid = pre_tuning_grid,
                                likelihood = likelihood,
                        is_prevalence = is_prevalence)
    
        ModelWithInits = lambda *args, **kwargs: Model(*args, **kwargs, optimisation_parameters_inits = alternative_inits)
    else:
        ModelWithInits = Model

    model = ModelWithInits(parameter_guidance, N, None, is_prevalence=is_prevalence)

    # define a global list of changes that is accessible in the recursive function
    tau = []

    def bin_seg(left_window, right_window, level=0, side = "global"):
        """
        Recursive function to perform binary segmentation.
        """

        nonlocal tau

        if verbose:
            print(f"Checking for {side} changes at level {level}, window: [{left_window}, {right_window}]")

        if right_window - left_window <= 1:
            return tau, model

        length_window = right_window - left_window

        if len(tau) == 0:
            # here we find the first change
            tau_candidate = tf.expand_dims(tf.cast(tf.linspace(1, length_window, length_window), dtype = tf.int32), axis =1)

        else:
            # removing larger taus than the right window
            local_tau = tf.boolean_mask(tau, (tau < right_window), axis=0)

            # here we find the next
            tau_candidate = tf.concat((tf.expand_dims(local_tau, axis = 0)*tf.ones((length_window, 1), dtype = tf.int32),  
                                       tf.expand_dims(tf.cast(tf.linspace(left_window + 1, right_window, length_window), dtype = tf.int32), axis =1)), axis = 1)

            

            # reshape the change param to match the length of local_tau
            change_param_length = model.params[model.change_par_keys[0]].get_shape()[-1]
            
            while tau_candidate.get_shape()[1] + 1 < change_param_length:
                model.remove_change_param()
                change_param_length = model.params[model.change_par_keys[0]].get_shape()[-1]


            while tau_candidate.get_shape()[1] + 1 > change_param_length:
                model.accept_change(0)
                change_param_length = model.params[model.change_par_keys[0]].get_shape()[-1]

            
            # sort all elements in the candidate list
            tau_candidate = tf.sort(tau_candidate, axis=1)

        # setting params to run in parallel over as many epidemics as the length of the window
        model.init_parallel_parameters(length_window)
        
        # THIS WILL NEED TO GO EVENTUALLY
        # replace larger taus in tau_candidate with the right window if larger than the right window, and save this in "tau_optim"
        # tau_optim = tf.where(tau_candidate > right_window, right_window*tf.ones_like(tau_candidate), tau_candidate)
            
        cusum, loss, params_history, log_likelihoods = GLR(tau_candidate, y[0:(right_window),...], likelihood, model)

        index_hat = tf.math.argmax(cusum)
        tau_star  = tau_candidate[index_hat,:]
        Q         = cusum[index_hat]

        if Q > thres:
            
            if verbose:
                print(f"Change detected at {side} level {level}, statistic: {Q}, tau_star: {tau_star.numpy()}")

            # here we have a change, so we append enlarge the tau list with the new change detected, making sure they are unique
            if isinstance(tau, list):
                tau = tf.convert_to_tensor(tau, dtype=tf.int32)
            tau = tf.unique(tf.concat([tf.cast(tau, tf.int32), tf.cast(tau_star, tf.int32)], axis=0)).y


            
            model.accept_change(index_hat)
            
            # Recursively call the function for the left and right segments
            bin_seg(left_window, int(left_window + index_hat), level + 1, "left")
            bin_seg(int(left_window + index_hat) + 1, int(right_window), level + 1, "right")


        else:
            if verbose:
                print(f"No change detected at level {level}, statistic: {Q}")

            if right_window == T:
                # here we finish with the final estimation
                model.final_estimation(length_window - 1)
            else: 
                model.reject_change(index_hat)


        
    # Call the binary segmentation function
    bin_seg(0, T)

    return tau, model, log_likelihoods


def epic_single_change(y, N, Model, parameter_guidance, thres, likelihood, is_prevalence=True, pre_tuning_grid="model_defaults", verbose=False):

    T = tf.shape(y)[0]

    # TODO think about a condition to check for an epidemic that is not interesting


    if pre_tuning_grid is not None:
        alternative_inits = pre_tuning(y, N = N, Model = Model,
                                parameter_guidance = parameter_guidance,
                                param_grid = pre_tuning_grid,
                                likelihood = likelihood,
                		is_prevalence = is_prevalence)
    
        ModelWithInits = lambda *args, **kwargs: Model(*args, **kwargs, optimisation_parameters_inits = alternative_inits)
    else:
        ModelWithInits = Model

    model = ModelWithInits(parameter_guidance, N, None, is_prevalence=is_prevalence)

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

    param_grid, param_to_optim = Model.init_tuning_procedure(grid = param_grid, parameter_guidance = parameter_guidance)

    num_candidates = tf.shape(list(param_grid.values())[0])[0].numpy()
    
    # Instantiate the model. Use the grid dimension (num_candidates) as the parallelisation window.
    model = Model(param_to_optim, N, None, is_prevalence=is_prevalence)
    model.init_parallel_parameters(num_candidates)
    
    for key in param_grid.keys():
         model.params[key] = param_grid[key]

    tau_candidate = tf.expand_dims(tf.cast(np.repeat(T, num_candidates), dtype=tf.int32), axis=1)

    my_optim = likelihood()
    my_optim.n_grad_steps = 200 #TODO: change this to handle different optimisers

    loss, params_history = my_optim.optimise_params(model, y, tau_candidate)

    log_likelihoods = my_optim.evaluate(model, y, tau_candidate)

    # Find the index of the candidate with the highest log likelihood.
    # tf.argmax returns a tensor; we use .numpy() to extract the value.
    best_idx = int(tf.argmax(log_likelihoods, axis=0).numpy())
    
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
    "gamma" : 0.13, 
    "beta"  : True 
    }

    changing_params_sim = {
    "beta"  : [0.3, 0.3]
    }

    pop_size = 1e10

    X_change, Y_change = simulate(
                Model = SIR,
                parameters_guidance = parameters_sim,
                change_param_values = changing_params_sim,
                cpts=[99],
                T = 100,
                N = pop_size)

    parameters_guidance = {
    "p_0I"  : 0.01,
    "p_0R"  : 0.0,
    "q_S"   : 0.0,
    "q_I"   : 0.1,
    "q_R"   : 0.0,
    "gamma" : 0.13,
    "beta"  : True   # beta are changing, so both True
    }

#     plt.plot(X_change[:,0,0], color = "green", label = "S")
#     plt.plot(X_change[:,0,1], color = "red",   label = "I")
#     plt.plot(Y_change[:,0,1], color = "purple",   label = "I obs")
#     plt.plot(X_change[:,0,2], color = "blue",  label = "R")
#     plt.legend()
#     plt.show()


        
#     # TODO ensure that when we run epic we are considering a non trivial epidemic (it did not die out)
    tau, model, cusum, loss, params_history, log_likelihoods = epic_single_change(Y_change, 
                                                                                  N = pop_size,
                                                                                  Model = SIR, 
                                          					  parameter_guidance= parameters_guidance,
                                           					  thres = 500,  
                                          					  likelihood = lambda: PAL(optimizer = lambda: tf.keras.optimizers.Adam(learning_rate=0.0001), n_grad_steps=1000), 
                                                                		#   pre_tuning_grid={
										# 	"beta"  : [0.1, 0.25, 0.5]
										#   },
                                          					  verbose=True)
    print(loss)

#     out_params = model.export_final_parameters()

#     for key in out_params.keys():
#         print("We have "+key+" to "+str(out_params[key]))
        
#     plt.plot(X_change[:,0,0], color = "green", label = "S")
#     plt.plot(X_change[:,0,1], color = "red",   label = "I")
#     plt.plot(X_change[:,0,2], color = "blue",  label = "R")
#     plt.legend()
#     plt.show()

#     # # TODO ensure that when we run epic we are considering a non trivial epidemic (it did not die out)
#     tau, model, cusum, loss, params_history, log_likelihoods = epic_single_change(Y_change, 
#                         N = pop_size, 
#                         Model = SIR, 
#                         parameter_guidance = parameters_guidance, 
#                         thres = 20, 
#                         likelihood = lambda: PAL(optimizer = lambda: tf.keras.optimizers.Adam(learning_rate=0.05), n_grad_steps=1500))


#     out_params = model.export_final_parameters()

#     for key in out_params.keys():
#         print("We have "+key+" to "+str(out_params[key]))

#     plt.plot(X_change[:,0,0], color = "green", label = "S")
#     plt.plot(X_change[:,0,1], color = "red",   label = "I")
#     plt.plot(X_change[:,0,2], color = "blue",  label = "R")
#     plt.legend()
#     plt.show()


    # # # SEIR

#     parameters_sim = {
#     "p_0E"  : 0.01,
#     "p_0I"  : 0.0,
#     "p_0R"  : 0.0,
#     "q_SE"  : 0.0,
#     "q_EI"  : True,
#     "q_IR"  : True,
#     "gamma" : 0.1,
#     "rho"   : 0.2,
#     "beta"  : True
#     }

#     changing_params_sim = {
#     "q_EI"  : [0.1, 0.1, 0.1, 0.5, 0.5],
#     "q_IR"  : [0.1, 0.1, 0.1, 0.5, 0.5],
#     "beta"  : [0.1, 0.25, 0.10, 0.4, 0.2]
#     }

#     pop_size = 1e10

#     X_change, Y_change = simulate(
#                 Model = SEIR,
#                 parameters_guidance = parameters_sim,
#                 change_param_values = changing_params_sim,
#                 is_prevalence=False,
#                 cpts=[20, 35, 90, 130],
#                 T = 200,
#                 N = pop_size)

#     parameters_guidance = {
#     "p_0E"  : False,
#     "p_0I"  : 0.0,
#     "p_0R"  : 0.0,
#     "q_SE"  : 0.0,
#     "q_EI"  : True,
#     "q_IR"  : True,
#     "gamma" : False,
#     "rho"   : False,
#     "beta"  : True
#     }

#     plt.plot(X_change[1:,0,0,1], color = "green", label = "SE")
#     plt.plot(X_change[1:,0,1,2], color = "red",   label = "EI")
#     plt.plot(X_change[1:,0,2,3], color = "blue",  label = "IR")

#     plt.plot(Y_change[:,0,0,1], color = "green", linestyle = "dashed", label = "SE")
#     plt.plot(Y_change[:,0,1,2], color = "red",   linestyle = "dashed", label = "EI")
#     plt.plot(Y_change[:,0,2,3], color = "blue",  linestyle = "dashed", label = "IR")

#     plt.legend()
#     plt.show()


        
#     # TODO ensure that when we run epic we are considering a non trivial epidemic (it did not die out)


#     # # # TODO ensure that when we run epic we are considering a non trivial epidemic (it did not die out)
#     change, model = epic(Y_change,
#                         method = "rolling",
#     			win_size = 20,
#     			N = pop_size,
#     			Model = SEIR,
#                 	is_prevalence=False,
#     			parameter_guidance = parameters_guidance, 
#     			thres = 500, 
#                         verbose=True,
#     					likelihood = lambda: PAL(is_prevalence=False, optimizer = lambda: tf.keras.optimizers.Adam(learning_rate=0.05), n_grad_steps=1500))


#     out_params = model.export_final_parameters()

#     for key in out_params.keys():
#         print("We have "+key+" to "+str(out_params[key]))
        
#     plt.plot(X_change[:,0,0], color = "green", label = "S")
#     plt.plot(X_change[:,0,1], color = "red",   label = "I")
#     plt.plot(X_change[:,0,2], color = "blue",  label = "R")
#     plt.legend()
#     plt.show()

#     # # TODO ensure that when we run epic we are considering a non trivial epidemic (it did not die out)
#     tau, model, cusum, loss, params_history, log_likelihoods = epic_single_change(Y_change, 
#                         N = pop_size, 
#                         Model = SIR, 
#                         parameter_guidance = parameters_guidance, 
#                         thres = 20, 
#                         likelihood = lambda: PAL(optimizer = lambda: tf.keras.optimizers.Adam(learning_rate=0.05), n_grad_steps=1500))


#     out_params = model.export_final_parameters()

#     for key in out_params.keys():
#         print("We have "+key+" to "+str(out_params[key]))

#     plt.plot(X_change[:,0,0], color = "green", label = "S")
#     plt.plot(X_change[:,0,1], color = "red",   label = "I")
#     plt.plot(X_change[:,0,2], color = "blue",  label = "R")
#     plt.legend()
#     plt.show()
