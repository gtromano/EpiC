import tensorflow as tf
import tensorflow_probability as tfp
import numpy as np

from model import SIR, SEIR, AsymptoticSIR

tf.function(jit_compile=True)
def simulate(Model, parameters_guidance, change_param_values, cpts, T, N, is_prevalence = True):

    '''
    Model is a constructor for a class Model()
    parameter guidance is the guidance for the parameters
    change_param_values are the values for the parameters that are said to change in the guidance
    cpts is the changepoint values
    T is the length of the sequence
    N is the population size
    '''
    if N>1e09:
        raise KeyError("The Multinomial sampling can only handle populations of 1e09 or lower.")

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
        y_t = model.observe_t(x_t, t, T, cpts)

        return x_t, y_t

    X, Y = tf.scan(body, tf.range(0, T), initializer = (x_0, y_0))

    return tf.concat((tf.expand_dims(x_0, axis = 0), X), axis = 0), Y

if __name__ == "__main__":
    
    import matplotlib.pyplot as plt

#     # change in beta and gamma
#     parameters_sim = {
#         "p_0I"  : 0.01,
#         "p_0R"  : 0.0,
#         "q_S"   : 0.0,
#         "q_I"   : 0.1,
#         "q_R"   : 0.0,
#         "gamma" : 0.25/1.5,  # both gamma and 
#         "beta"  : True   # beta are changing, so both True
#     }

#     # this bit is just for the changing parameters that do not need to be estimated
#     # since they're given for the simulation
#     changing_params_sim = {
#         'beta'  : [0.25, 0.15]
#     }

#     X_change, Y_change = simulate(
#         Model = SIR,
#         parameters_guidance = parameters_sim,
#         change_param_values=changing_params_sim,
#         cpts=[50],
#         T = 200,
#         N = 10000)

#     plt.plot(X_change[:,0,0], color = "green", label = "S")
#     plt.plot(X_change[:,0,1], color = "red", label = "I")
#     plt.plot(X_change[:,0,2], color = "blue", label = "R") 
#     plt.xlabel("Time", fontsize=14)
#     plt.ylabel("Counts", fontsize=14)
#     plt.legend(fontsize=14) 
# #     plt.plot(Y_change[:,0,1], color = "red")  
# #     plt.plot(X_change[:,0,2], color = "blue")
#     plt.show()

    
    import matplotlib.pyplot as plt

    # change in beta and gamma
    parameters_sim = {
        "p_0I"  : 0.01,
        "p_0R"  : 0.01,
        "q_S"   : 0.0,
        "q_I"   : 0.1,
        "q_R"   : 0.0,
        "gamma" : 0.1,  # both gamma and 
        "beta"  : True   # beta are changing, so both True
    }

    # # change in beta and gamma
    # parameters_sim_incidence = {
    #     "p_0I"  : 0.01,
    #     "p_0R"  : 0.01,
    #     "q_SI"  : True,
    #     "q_IR"  : 0.0,
    #     "gamma" : 0.1,  # both gamma and 
    #     "beta"  : True   # beta are changing, so both True
    # }

    # this bit is just for the changing parameters that do not need to be estimated
    # since they're given for the simulation
    changing_params_sim = {
        'beta'  : [0.2, 0.1, 0.5]
    }

    X_change, Y_change = simulate(
        Model = AsymptoticSIR,
        parameters_guidance = parameters_sim,
        change_param_values=changing_params_sim,
        cpts=[30, 100],
        T = 200,
        N = 1)
    
    plt.plot(X_change[:,0,0], color = "green", label = "S")
    plt.plot(X_change[:,0,1], color = "red", label = "I")
    plt.plot(X_change[:,0,2], color = "blue", label = "R") 
    plt.xlabel("Time", fontsize=14)
    plt.ylabel("Counts", fontsize=14)
    plt.legend(fontsize=14) 
    plt.show()

    # make a new figure and plot the y
    plt.plot(Y_change[:,0,1], color = "orange", label = "Observed Infected")
    plt.xlabel("Time", fontsize=14)
    plt.ylabel("Counts", fontsize=14)
    plt.legend(fontsize=14) 
    plt.show()  


    print(Y_change)

    # X_change_incidence, Y_change_incidence = simulate(
    #     Model = SIR,
    #     parameters_guidance = parameters_sim_incidence,
    #     change_param_values=changing_params_sim,
    #     is_prevalence= False,
    #     cpts=[30, 100],
    #     T = 200,
    #     N = 100000)    
    
    # plt.plot(X_change_incidence[:,0,0,1], color = "red")
    # plt.plot(Y_change_incidence[:,0,0,1], color = "purple")
    # plt.plot(tf.reduce_sum(X_change_incidence, axis = -2)[:,0,1], color = "blue")
    # plt.show()
