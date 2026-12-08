import tensorflow as tf
import numpy as np

from .model import AsymptoticCompartmentalModel

def simulate(Model, parameters_guidance, change_param_values, cpts, T, N, is_prevalence = True):

    '''
    Model is a constructor for a class Model()
    parameter guidance is the guidance for the parameters
    change_param_values are the values for the parameters that are said to change in the guidance
    cpts is the changepoint values
    T is the length of the sequence
    N is the population size

    Runs eagerly, on purpose. Under tf.function(jit_compile=True) the random draws ignore seeds
    and every new process draws the same path, so independent replicates (one process each in
    the simulation study) would all be identical.
    '''
    N = float(N)

    if issubclass(Model, AsymptoticCompartmentalModel):
        raise TypeError(f"{Model.__name__} is the deterministic limit of a model and cannot be simulated. Simulate from the stochastic model (e.g. SIR) instead.")

    # the draws are float32, which holds every integer only up to 2^24
    if N > 2**24:
        raise ValueError(f"The simulation runs in float32 and represents counts exactly only up to 2^24 = {2**24}, so N must not exceed this (got {N}).")

    # work on a copy, so that the caller's guidance is not changed
    parameters_guidance = dict(parameters_guidance)

    for key, value in parameters_guidance.items():
        if value is False:
            print(f"Warning: Found False value for key '{key}'. Converting to True.")
            parameters_guidance[key] = value = True

        if value is True:
            if len(change_param_values[key]) != len(cpts) + 1:
                raise ValueError("Length of the parameter values for the changing parameter is not equal to the length of the segments (cpts + 1).")

    
    model = Model(parameters_guidance = parameters_guidance, N = N, change_param_values = change_param_values, is_prevalence = is_prevalence)
    
    # initializing the simulation changepoint tensor
    cpts = tf.convert_to_tensor(np.array([cpts]), dtype = tf.int32)

    return _simulate_path(model, cpts, T)


def _simulate_path(model, cpts, T):

    x_0 = model.step_0()
    y_0 = -10*tf.ones(tf.shape(x_0))

    def body(input, t):

        x_tm1, _ = input
        x_t = model.step_t(x_tm1, t, T, cpts)
        y_t = model.observe_t(x_t, t, T, cpts)

        return x_t, y_t

    X, Y = tf.scan(body, tf.range(0, T), initializer = (x_0, y_0))

    return tf.concat((tf.expand_dims(x_0, axis = 0), X), axis = 0), Y