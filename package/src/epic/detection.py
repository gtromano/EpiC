import warnings

import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp


def check_is_prevalence(likelihood, is_prevalence):
    # the drivers build the model with is_prevalence themselves, so only the likelihood can disagree
    likelihood_is_prevalence = getattr(likelihood(), "is_prevalence", None)
    if likelihood_is_prevalence is not None and likelihood_is_prevalence != is_prevalence:
        raise TypeError(f"is_prevalence={is_prevalence} was given, but the likelihood was built with is_prevalence={likelihood_is_prevalence}. Pass the same value to both, e.g. likelihood = lambda: PAL(is_prevalence={is_prevalence}).")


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
         win_size=None, first_iter=None,
         stop_at_first_change=False, verbose=False, pre_tuning_steps=200):
    """
    EpiC: detection of multiple changepoints with a growing window (Algorithm 1 of the paper).

    Parameters:
    - y: observations, a tensor whose first dimension is time (length T)
    - N: population size
    - Model: model class, e.g. SIR, SEIR or SEIRAH
    - parameter_guidance: dict with one entry per model parameter: True if it changes at the
      changepoints, False if it is unknown but constant, or its known value
    - thres: threshold for the test statistic, non-negative
    - likelihood: function without arguments that returns a fresh likelihood object, e.g.
      lambda: PAL(n_grad_steps=1000)
    - is_prevalence: True for prevalence data, False for incidence data
    - pre_tuning_grid: grid for the search of starting values ("model_defaults", a dict with
      lists of values per parameter, or None to skip the search)
    - pre_tuning_steps: number of gradient steps of each run of the pre-tuning search
      (n_pre in the paper); the learning rate is the one of the likelihood's optimiser
    - win_size: window size W, used for the initial window and to enlarge it (required)
    - first_iter: size of the first window, win_size if None
    - stop_at_first_change: return as soon as the first change is detected
    - verbose: print progress

    Returns:
    - tau: estimated changepoints, a sorted 1-D int32 tensor, empty if none is detected. A
      changepoint tau means that y[0:tau] come before the change and y[tau:] after it (see
      ModelGeneric.choose_param)
    - model: the fitted model, finalised, with one parameter value per segment for the
      changing parameters
    - log_likelihoods: log-likelihoods of the candidates of the last window; the last entry
      is the fit with no further change
    """

    if win_size is None:
        raise ValueError("win_size must be specified.")

    # the no-change candidate has cusum 0, so a negative threshold would accept it as a change
    if thres < 0:
        raise ValueError(f"thres must be non-negative, got {thres}.")

    check_is_prevalence(likelihood, is_prevalence)

    if first_iter is None:
        first_iter = win_size

    T = tf.shape(y)[0]

    if pre_tuning_grid is not None:
        alternative_inits = pre_tuning(y, N = N, Model = Model,
                                parameter_guidance = parameter_guidance,
                                param_grid = pre_tuning_grid,
                                likelihood = likelihood,
                                is_prevalence = is_prevalence,
                                n_grad_steps = pre_tuning_steps)
    
        ModelWithInits = lambda *args, **kwargs: Model(*args, **kwargs, optimisation_parameters_inits = alternative_inits)
    else:
        ModelWithInits = Model

    model = ModelWithInits(parameter_guidance, N, None, is_prevalence=is_prevalence)

    tau  = tf.zeros((0,), dtype = tf.int32)
    left_window = 0
    right_window = min(first_iter, T)

    while True:

        if verbose:
            print("Time step analysed:" , right_window)

        length_window = right_window - left_window

        # setting params to run in parallel over as many epidemics as the length of the window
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
                # accept_change has added a segment for the next window; drop it
                model.final_estimation(0)
                return tau, model, log_likelihoods

        else:
            if right_window == T:
                model.final_estimation(length_window - 1)
                return tau, model, log_likelihoods

            model.reject_change(index_hat)
            right_window = min(right_window + win_size, T)


def epic_single_change(y, N, Model, parameter_guidance, thres, likelihood, is_prevalence=True, pre_tuning_grid="model_defaults", verbose=False, pre_tuning_steps=200):
    """
    Test for a single changepoint over the whole series (Section 2.3 of the paper).

    The arguments are those of epic(), without the window arguments.

    Returns:
    - tau: the estimated changepoint, a 1-D int32 tensor of length 1, empty if none is detected.
      tau means that y[0:tau] come before the change and y[tau:] after it (see
      ModelGeneric.choose_param)
    - model: the fitted model, finalised, with one parameter value per segment for the
      changing parameters
    - cusum: test statistic for every candidate tau = 1, ..., T; the last one (T) is the no-change fit
    - loss, params_history: optimisation history, see PAL.optimise_params
    - log_likelihoods: log-likelihoods of the candidates
    """

    # the no-change candidate has cusum 0, so a negative threshold would accept it as a change
    if thres < 0:
        raise ValueError(f"thres must be non-negative, got {thres}.")

    check_is_prevalence(likelihood, is_prevalence)

    T = tf.shape(y)[0]

    # TODO think about a condition to check for an epidemic that is not interesting


    if pre_tuning_grid is not None:
        alternative_inits = pre_tuning(y, N = N, Model = Model,
                                parameter_guidance = parameter_guidance,
                                param_grid = pre_tuning_grid,
                                likelihood = likelihood,
                                is_prevalence = is_prevalence,
                                n_grad_steps = pre_tuning_steps)
    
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

    if verbose:
        print("Statistic:" , Q.numpy(), "at:", tau_star.numpy())

    if Q > thres:
        tau  = tau_star
        model.accept_change(index_hat) 
        model.final_estimation(0)

    else:
        tau = tf.zeros((0,), dtype = tf.int32)
        model.final_estimation(T-1)
              
    return tau, model, cusum, loss, params_history, log_likelihoods


def pre_tuning(y, N, Model, parameter_guidance, param_grid, likelihood, is_prevalence=True, n_grad_steps=200):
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
        n_grad_steps: number of gradient steps of each run (n_pre in the paper)
    
    Returns:
        new_inits: Dictionary with best parameter values
    """
    T = tf.shape(y)[0]

    param_grid, param_to_optim = Model.init_tuning_procedure(grid = param_grid, parameter_guidance = parameter_guidance)

    if param_grid:
        num_candidates = tf.shape(list(param_grid.values())[0])[0].numpy()
    else:
        num_candidates = 1
    
    # Instantiate the model. Use the grid dimension (num_candidates) as the parallelisation window.
    model = Model(param_to_optim, N, None, is_prevalence=is_prevalence)
    model.init_parallel_parameters(num_candidates)
    
    for key in param_grid.keys():
         model.params[key] = param_grid[key]

    tau_candidate = tf.expand_dims(tf.cast(np.repeat(T, num_candidates), dtype=tf.int32), axis=1)

    my_optim = likelihood()
    # the step count is passed to this call only, as my_optim may be an instance shared with the main fit
    loss, params_history = my_optim.optimise_params(model, y, tau_candidate, n_grad_steps = n_grad_steps)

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