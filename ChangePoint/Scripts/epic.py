import tensorflow as tf

def GLR(tau_candidate, y_rw, likelihood, model):

    my_optim = likelihood()

    loss = my_optim.optimise_params(model, y_rw, tau_candidate)

    log_likelihoods = my_optim.evaluate(model, y_rw, tau_candidate)

    calQ              = -(log_likelihoods[-1] - log_likelihoods)


    # optim_params  = [tf.math.exp(log_beta[index_hat,:])]

    return calQ


    #tau_candidate, Q, beta, beta_no_chage = PAL_glr(tau_candidate, beta, y_1t[0:(right_window),...], N, p_0_multi, gamma_multi, q_multi, n_grad_iterations)
    pass

def epic(y, N, Model, parameter_guidance, thres, win_size, likelihood):

    T = tf.shape(y)[0]

    tau  = []

    model = Model(parameter_guidance, N, None)

    left_window = 0
    right_window = win_size
    length_window = win_size

    while right_window < T:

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

        calQ = GLR(tau_candidate, y[0:(right_window),...], likelihood, model)

        index_hat = tf.math.argmax(calQ)
        tau_star  = tau_candidate[index_hat,:]
        Q         = calQ[index_hat]

        if Q > thres:
            tau  = tau_star
            model.accept_change(index_hat) 
            left_window   = tau[-1]
            right_window  = tau[-1] + win_size
            length_window = win_size

        else:
            model.reject_change(index_hat)
            right_window += win_size
            length_window += win_size
        
    model.init_final_estimation()
    calQ = GLR([tau], y, likelihood, model)
                
    return tau, model


if __name__ == "__main__":

    from model import SIR
    from likelihoods import PAL

    import numpy as np
    import pandas as pd
    import plotnine as p
    import matplotlib.pyplot as plt
    from simulate import simulate

    ### CHANGE IN BOTH GAMMA AND BETA ###

    # change in beta and gamma
    parameters_sim = {
        "p_0"    : [0.99, 0.01, 0.0],
        "q"     : [0.0, 0.1, 0.0],
        "gamma" : True,  # both gamma and 
        "beta"  : True   # beta are changing, so both True
    }

    # this bit is just for the changing parameters that do not need to be estimated
    # since they're given for the simulation
    changing_params_sim = {
        'gamma' : [0.1, 0.15, .1],
        'beta'  : [0.15, 0.05, 0.5]
    }

    X_change, Y_change = simulate(
        Model = SIR,
        parameters_guidance = parameters_sim,
        change_param_values=changing_params_sim,
        cpts=[40, 100],
        T = 200,
        N = 100000)
    #TODO check with 100000 people as there might be a bug with the normalization of the lambdas?
    
    df = pd.DataFrame({"time_steps": np.arange(1, 201), "Y_change": Y_change[:, 0, 1]})
    print(
        p.ggplot(df, p.aes(x="time_steps", y="Y_change"))
        + p.geom_line(color="red")
        + p.labs(title="", x="Time Steps", y="Y Change")
        + p.theme_bw()  
    )

    # first test run of epic

    parameters_guidance = {
        "p_0"    : [0.99, 0.01, 0.0],
        "q"     : [0.0, 0.1, 0.0],
        "gamma" : True, 
        "beta"  : True 
    }


    # # THIS IS THE SIMPLE ONE-CHANGE IMPLEMENTATION (SET THE WINDOW SIZE TO THE LENGTH OF DATA -1)
    # change, model = epic(Y_change, N =10000, Model = SIR, parameter_guidance = parameters_guidance, thres = 123, win_size=199, likelihood = PAL)
    
    # print(change)
    # print(tf.exp(model.params['beta']), tf.exp(model.params['gamma']))

    # THIS IS THE MULTIPLE CHANGES IMPLEMENTATION
    change, model = epic(Y_change, N =100000, Model = SIR, parameter_guidance = parameters_guidance, thres = 25, win_size=80, likelihood = lambda: PAL(n_grad_steps = 1000))

    print(change)
    out_params = model.export_final_parameters()
    print("beta est:", out_params['beta'])
    print("gamma est:", out_params['gamma'])


    # second test run of epic (gamma known and fixed) 
    # parameters_guidance = {
    #     "p_0"    : [0.99, 0.01, 0.0],
    #     "q"     : [0.0, 0.1, 0.0],
    #     "gamma" : .2, 
    #     "beta"  : True 
    # }
    
    # change, model = epic(Y_change, N =100000, Model = SIR, parameter_guidance = parameters_guidance, thres = 25, win_size=80, likelihood = lambda: PAL(n_grad_steps = 2000))

    # print(change)
    # out_params = model.export_final_parameters()
    # print("beta est:", out_params['beta'])
    # print("gamma est:", out_params['gamma'])
    
    
    # third test run of epic (gamma known and fixed) 
    # parameters_guidance = {
    #     "p_0"    : [0.99, 0.01, 0.0],
    #     "q"     : [0.0, 0.1, 0.0],
    #     "gamma" : .2, 
    #     "beta"  : True 
    # }
    
    # change, model = epic(Y_change, N =100000, Model = SIR, parameter_guidance = parameters_guidance, thres = 25, win_size=80, likelihood = lambda: PAL(n_grad_steps = 2000))

    # print(change)
    # out_params = model.export_final_parameters()
    # print("beta est:", out_params['beta'])
    # print("gamma est:", out_params['gamma'])