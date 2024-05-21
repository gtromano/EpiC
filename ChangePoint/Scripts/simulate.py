import tensorflow as tf
import tensorflow_probability as tfp
import numpy as np

from model import SIR

def simulate(Model, parameters_guidance, change_param_values, cpts, T, N):

    '''
    Model is a constructor for a class Model()
    parameter guidance is the guidance for the parameters
    change_param_values are the values for the parameters that are said to change in the guidance
    cpts is the changepoint values
    T is the length of the sequence
    N is the population size
    '''

    for key, value in parameters_guidance.items():
        if isinstance(value, bool) and value is False:
            print(f"Warning: Found False value for key '{key}'. Converting to True.")
            parameters_guidance[key] = True
        
        if isinstance(value, bool) and value is True:
            if len(change_param_values[key]) != len(cpts) + 1:
                raise KeyError("Length of the parameter values for the changing parameter is not equal to the length of the segments (cpts + 1).")

    
    model = Model(parameters_guidance = parameters_guidance, N = N, mode = "simulate")

    # TODO: move in the body of the model
    # initializing the changing parameters values 
    for key in model.change_par_keys:
        model.params[key] = tf.convert_to_tensor([change_param_values[key]], dtype = tf.float32)
    
    # initializing the simulation changepoint tensor
    cpts = tf.convert_to_tensor(np.array([cpts]), dtype = tf.int32)

    x_0 = model.SIR_step_0()
    y_0 = -10*tf.ones(tf.shape(x_0))

    def body(input, t):

        x_tm1, _ = input
        x_t = model.SIR_step_t(x_tm1, t, T, cpts)
        y_t = model.SIR_observe_t(x_t)

        return x_t, y_t

    X, Y = tf.scan(body, tf.range(0, T), initializer = (x_0, y_0))

    return tf.concat((tf.expand_dims(x_0, axis = 0), X), axis = 0), Y

if __name__ == "__main__":
    
    ### CHANGE IN BOTH GAMMA AND BETA ###

    ### trying to recreate the simulation with just the changing beta
    parameters_sim = {
        "p_0"    : [0.99, 0.01, 0.0],
        "q"     : [0.0, 0.1, 0.0],
        "gamma" : True,  # both gamma and 
        "beta"  : True   # beta are changing, so both True
    }

    # this bit is just for the changing parameters that do not need to be estimated
    # since they're given for the simulation
    changing_params_sim = {
        "gamma" :[.3, 0.05, .5],
        "beta" :[.2, .05, .5]
    }

    X_change, Y_change = simulate(
        Model = SIR,
        parameters_guidance = parameters_sim,
        change_param_values=changing_params_sim,
        cpts=[30, 100],
        T = 200,
        N = 10000)

    import pandas as pd
    import plotnine as p

    df = pd.DataFrame({"time_steps": np.arange(1, 201), "Y_change": Y_change[:, 0, 1]})
    print(
        p.ggplot(df, p.aes(x="time_steps", y="Y_change"))
        + p.geom_line(color="red")
        + p.labs(title="", x="Time Steps", y="Y Change")
        + p.theme_bw()  
    )
