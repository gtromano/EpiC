import tensorflow as tf
import tensorflow_probability as tfp
import numpy as np

from model import SIR, SEIR

def simulate(Model, parameters_guidance, change_param_values, cpts, T, N, is_prevalence = True):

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

    
    model = Model(parameters_guidance = parameters_guidance, N = N, change_param_values = change_param_values, is_prevalence = is_prevalence)
    
    # initializing the simulation changepoint tensor
    cpts = tf.convert_to_tensor(np.array([cpts]), dtype = tf.int32)

    x_0 = model.step_0()
    y_0 = -10*tf.ones(tf.shape(x_0))

    def body(input, t):

        x_tm1, _ = input
        x_t = model.step_t(x_tm1, t, T, cpts)
        y_t = model.observe_t(x_t)

        return x_t, y_t

    X, Y = tf.scan(body, tf.range(0, T), initializer = (x_0, y_0))

    return tf.concat((tf.expand_dims(x_0, axis = 0), X), axis = 0), Y

if __name__ == "__main__":

#     # no change
#     parameters_sim = {
#         "p_0"    : [0.99, 0.01, 0.0],
#         "q"     : [0.0, 0.1, 0.0],
#         "gamma" : 0.1,  # both gamma and 
#         "beta"  : 0.2   # beta are changing, so both True
#     }

#     # no change incidence
#     parameters_sim_incidence = {
#         "p_0"    : [0.99, 0.01, 0.0],
#         "q"     : [[0.0, 0.1, 0.0],
#                    [0.0, 0.0, 0.9],
#            	   [0.0, 0.0, 0.0],],
#         "gamma" : 0.1,  # both gamma and 
#         "beta"  : 0.2   # beta are changing, so both True
#     }

#     # this bit is just for the changing parameters that do not need to be estimated
#     # since they're given for the simulation
#     changing_params_sim = {
        
#     }

#     X_change, Y_change = simulate(
#         Model = SIR,
#         parameters_guidance = parameters_sim,
#         change_param_values=changing_params_sim,
#         cpts=[30, 100],
#         T = 200,
#         N = 10000)
    
#     X_incidence_change, Y_incidence_change = simulate(
#         Model = SIR_incidence,
#         parameters_guidance = parameters_sim_incidence,
#         change_param_values=changing_params_sim,
#         cpts=[30, 100],
#         T = 200,
#         N = 10000)
    
    import matplotlib.pyplot as plt

#     # summing the rows of the incidence dataset should give the same data
#     plt.plot(X_change[:,0,1], color = "red")
#     plt.plot(tf.reduce_sum(X_incidence_change, axis = -2)[:,0,1], color = "orange")
#     plt.show()

#     # You and you fucking ggmerda
#     import pandas as pd
#     import plotnine as p

#     df = pd.DataFrame({"time_steps": np.arange(0, 201), "X_change": X_change[:, 0, 1]})
#     print(
#         p.ggplot(df, p.aes(x="time_steps", y="X_change"))
#         + p.geom_line(color="red")
#         + p.labs(title="", x="Time Steps", y="X Change")
#         + p.theme_bw()  
#     )

#     df = pd.DataFrame({"time_steps": np.arange(1, 201), "Y_change": Y_change[:, 0, 1]})
#     print(
#         p.ggplot(df, p.aes(x="time_steps", y="Y_change"))
#         + p.geom_line(color="red")
#         + p.labs(title="", x="Time Steps", y="Y Change")
#         + p.theme_bw()  
#     )


    # change in beta and gamma
    parameters_sim = {
        "p_0I"  : 0.01,
        "p_0R"  : 0.01,
        "q_S"   : 0.0,
        "q_I"   : 0.1,
        "q_R"   : 0.0,
        "gamma" : True,  # both gamma and 
        "beta"  : True   # beta are changing, so both True
    }

    # change in beta and gamma
    parameters_sim_incidence = {
        "p_0I"  : 0.01,
        "p_0R"  : 0.01,
        "q_SI"  : 0.1,
        "q_IR"  : 0.0,
        "gamma" : True,  # both gamma and 
        "beta"  : True   # beta are changing, so both True
    }

#     # change in beta and gamma
#     parameters_sim_SEIR_incidence = {
#         "p_0"    : [0.99, 0.01, 0.0, 0.0],
#         "q"     : [[0.0, 0.0, 0.0, 0.0],
#                    [0.0, 0.0, 0.1, 0.0],
#                    [0.0, 0.0, 0.0, 0.9],
#            	   [0.0, 0.0, 0.0, 0.0],],
#         "rho": 0.1,
#         "gamma" : True,  # both gamma and 
#         "beta"  : True   # beta are changing, so both True
#     }

    # this bit is just for the changing parameters that do not need to be estimated
    # since they're given for the simulation
    changing_params_sim = {
        'gamma' : [0.1, 0.15, .1],
        'beta'  : [0.2, 0.1, 0.5]
    }

    X_change, Y_change = simulate(
        Model = SIR,
        parameters_guidance = parameters_sim,
        change_param_values=changing_params_sim,
        cpts=[30, 100],
        T = 200,
        N = 10000)
    
    X_change_incidence, Y_change_incidence = simulate(
        Model = SIR,
        parameters_guidance = parameters_sim_incidence,
        change_param_values=changing_params_sim,
        is_prevalence= False,
        cpts=[30, 100],
        T = 200,
        N = 10000)    
    
#     X_change_SEIR_incidence, Y_change_SEIR_incidence = simulate(
#         Model = SEIR,
#         parameters_guidance = parameters_sim_SEIR_incidence,
#         change_param_values=changing_params_sim,
#         is_prevalence=False,
#         cpts=[30, 100],
#         T = 200,
#         N = 10000)

    plt.plot(X_change[:,0,1], color = "red")
    plt.plot(tf.reduce_sum(X_change_incidence, axis = -2)[:,0,1], color = "orange")
#     plt.plot(tf.reduce_sum(X_change_SEIR_incidence, axis = -2)[:,0,2], color = "black")
    plt.show()

#     import pandas as pd
#     import plotnine as p

#     df = pd.DataFrame({"time_steps": np.arange(0, 201), "X_change": X_change[:, 0, 1]})
#     print(
#         p.ggplot(df, p.aes(x="time_steps", y="X_change"))
#         + p.geom_line(color="red")
#         + p.labs(title="", x="Time Steps", y="X Change")
#         + p.theme_bw()  
#     )

#     df = pd.DataFrame({"time_steps": np.arange(1, 201), "Y_change": Y_change[:, 0, 1]})
#     print(
#         p.ggplot(df, p.aes(x="time_steps", y="Y_change"))
#         + p.geom_line(color="red")
#         + p.labs(title="", x="Time Steps", y="Y Change")
#         + p.theme_bw()  
#     )
