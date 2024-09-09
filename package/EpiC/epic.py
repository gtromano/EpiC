import tensorflow as tf

def GLR(tau_candidate, y_rw, likelihood, model):

    my_optim = likelihood()

    loss = my_optim.optimise_params(model, y_rw, tau_candidate)

    log_likelihoods = my_optim.evaluate(model, y_rw, tau_candidate)


    # last one is the no-change cost
    return -log_likelihoods[-1] + log_likelihoods


def epic(y, N, Model, parameter_guidance, thres, win_size, likelihood, first_iter=None, stop_at_first_change=False, verbose=False):

    if first_iter is None:
        first_iter = win_size

    T = tf.shape(y)[0]

    tau  = []

    model = Model(parameter_guidance, N, None)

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

        calQ = GLR(tau_candidate, y[0:(right_window),...], likelihood, model)

        index_hat = tf.math.argmax(calQ)
        tau_star  = tau_candidate[index_hat,:]
        Q         = calQ[index_hat]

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
#    calQ = GLR([tau], y, likelihood, model)            
    return tau, model


def epic_single_change(y, N, Model, parameter_guidance, thres, likelihood, verbose=False):

    T = tf.shape(y)[0]

    model = Model(parameter_guidance, N, None)

    # setting params to run in parallel over the epidemic time
    model.init_parallel_parameters(T)

    tau_candidate = tf.expand_dims(tf.cast(tf.linspace(1, T, T), dtype = tf.int32), axis =1)

    calQ = GLR(tau_candidate, y, likelihood, model)

    index_hat = tf.math.argmax(calQ)
    tau_star  = tau_candidate[index_hat,:]
    Q         = calQ[index_hat]

    if Q > thres:
        tau  = tau_star
        model.accept_change(index_hat) 
        model.final_estimation(0)

    else:
        tau = []
        model.final_estimation(T-1)
              
    return tau, model, calQ

def epic_sequential_experimental(y, N, Model, parameter_guidance, thres, win_size, likelihood, verbose=False, pruning=False):

    T = tf.shape(y)[0]

    tau  = []

    model = Model(parameter_guidance, N, None)

    left_window = 0
    right_window = min(win_size, T)

    first_iter = True

    while right_window <= T:

        if verbose:
            print("Time step analysed:" , right_window)

        length_window = right_window - left_window
        
        if first_iter:
            model.init_parallel_parameters(length_window)
        else:
            # setting params to run in parallel over as many epidemics as the length of the window
            # TODO: check if we need to add any difference in case we do not detect a change (this was not in the previous version either)
            for key in model.params:
                if tf.shape(tf.shape(model.params[key]))==1: #(key == "beta" or key == "gamma") and (key not in model.change_par_keys):
                    model.params[key] = model.params[key]*tf.ones((length_window))
                else:
                    # Get the last row of the tensor
                    last_row = model.params[key][-1]

                    # Add an extra dimension to make it a 2D tensor
                    last_row = tf.expand_dims(last_row, axis=0)

                    # Concatenate the original tensor with the last row
                    model.params[key] = tf.concat([model.params[key], last_row], axis=0)

           
        # init of the tau_candidate list
        if first_iter:
            tau_candidate = tf.expand_dims(tf.cast(tf.linspace(1, length_window, length_window), dtype = tf.int32), axis =1)
        else:
            # adding last point
            last_point = tf.constant([right_window], shape=(1, 1), dtype=tf.int32)

            # Concatenate tau_candidate with len_w_tensor
            tau_candidate = tf.concat([tau_candidate, last_point], axis=0)


        calQ = GLR(tau_candidate, y[0:(right_window),...], likelihood, model)

        index_hat = tf.math.argmax(calQ)
        tau_star  = tau_candidate[index_hat,:]
        Q         = calQ[index_hat]

        # experimental pruning stuff
        # TODO: CHECK THE MATH OF WHAT WE NEED WITH THE POISSON APPROX LIKELIHOOD
        if pruning:
            from scipy.spatial import ConvexHull
            aaa = np.vstack([tau_candidate.numpy().T, model.params['beta'].numpy()[:, 0], model.params['gamma'].numpy()[:, 0] ])
            aaa = aaa.T
            out = ConvexHull(aaa)
            vert = tf.cast(out.vertices, dtype = tf.int32)
            print("Points on the hull", vert.shape)
            tau_candidate = tf.gather(tau_candidate, vert)
            print(tau_candidate)
            for key in model.params:
                if tf.shape(tf.shape(model.params[key]))==1: #(key == "beta" or key == "gamma") and (key not in model.change_par_keys):
                    pass # TODO: see what to do here
                else:
                    # Concatenate the original tensor with the last row
                    model.params[key] = tf.gather(model.params[key], vert)


        
        # if True:
        #     from scipy.spatial import ConvexHull
        #     aaa = np.vstack([tau_candidate.numpy().T, model.params['beta'].numpy()[:, 0], model.params['gamma'].numpy()[:, 0] ])
        #     aaa = aaa.T
        #     out = ConvexHull(aaa)
        #     vert = tf.cast(out.vertices, dtype = tf.int32)
        #     print("Points on the hull", vert.shape)
        #     print("Opt in list:", tau_star in tf.gather(tau_candidate, vert))

        #     tf.gather(tau_candidate, vert)

        if Q > thres:
            # in online if we detect something, we quit! 
            if verbose:
                print("Time step analysed:" , right_window)
                print("Detected a change with :", Q)
                print("and:", tau_star)
            
            tau  = tau_star
            model.accept_change(index_hat)
            break

        else:
            if right_window == T:
                model.final_estimation(length_window - 1)
                return tau, model
            
            # this is needed for devel over pruning
            first_iter = False
            #model.reject_change(index_hat)
            right_window = min(right_window + 1, T)
        
#    model.init_final_estimation()
#    calQ = GLR([tau], y, likelihood, model)            
    return tau, model


if __name__ == "__main__":

    from model import SIR, SIR_incidence
    from likelihoods import PAL, PAL_incidence

    import numpy as np
    import plotnine as p
    import matplotlib.pyplot as plt
    from simulate import simulate
    from utils import plot_epidemic

#     ### CHANGE IN BOTH GAMMA AND BETA ###

    # # change in beta and gamma
    # parameters_sim = {
    #     "p_0"    : [0.99, 0.01, 0.0],
    #     "q"     : [0.0, 0.1, 0.0],
    #     "gamma" : True,  # both gamma and 
    #     "beta"  : True   # beta are changing, so both True
    # }

    # # this bit is just for the changing parameters that do not need to be estimated
    # # since they're given for the simulation
    # changing_params_sim = {
    #     'gamma' : [0.1, 0.15, .1],
    #     'beta'  : [0.15, 0.05, 0.5]
    # }

    # X_change, Y_change = simulate(
    #     Model = SIR,
    #     parameters_guidance = parameters_sim,
    #     change_param_values=changing_params_sim,
    #     cpts=[45, 100],
    #     T = 200,
    #     N = 100000)
    # #TODO check with 100000 people as there might be a bug with the normalization of the lambdas?
    
    # # first test run of epic

    # parameters_guidance = {
    #     "p_0"    : [0.99, 0.01, 0.0],
    #     "q"     : [0.0, 0.1, 0.0],
    #     "gamma" : True, 
    #     "beta"  : True 
    # }


 
    # # THIS IS THE MULTIPLE CHANGES IMPLEMENTATION
    # change, model = epic(Y_change, N =100000, Model = SIR, parameter_guidance = parameters_guidance, thres = 25, win_size=80, likelihood = lambda: PAL(n_grad_steps = 1000))

    # print(change)
    # out_params = model.export_final_parameters()
    # print("beta est:", out_params['beta'])
    # print("gamma est:", out_params['gamma'])
    # plot_epidemic(Y_change[:, 0, 1], change).show()


#     # # second test run of epic (gamma known and fixed) 
#     # parameters_guidance = {
#     #     "p_0"    : [0.99, 0.01, 0.0],
#     #     "q"     : [0.0, 0.1, 0.0],
#     #     "gamma" : .2, 
#     #     "beta"  : True 
#     # }
    
#     # change, model = epic(Y_change, N =100000, Model = SIR, parameter_guidance = parameters_guidance, thres = 25, win_size=80, likelihood = lambda: PAL(n_grad_steps = 2000))

#     # print(change)
#     # out_params = model.export_final_parameters()
#     # print("beta est:", out_params['beta'])
#     # print("gamma est:", out_params['gamma'])
    
    
# #    third test run of epic (gamma unknown and estimated) 
#     parameters_guidance = {
#         "p_0"    : [0.99, 0.01, 0.0],
#         "q"     : [0.0, 0.1, 0.0],
#         "gamma" : False, 
#         "beta"  : True 
#     }
    
#     change, model = epic(Y_change, N =100000, Model = SIR, parameter_guidance = parameters_guidance, thres = 25, win_size=80, likelihood = lambda: PAL(n_grad_steps = 2000), verbose=True)

#     print(change)
#     out_params = model.export_final_parameters()
#     print("beta est:", out_params['beta'])
#     print("gamma est:", out_params['gamma'])
#     plot_epidemic(Y_change[:, 0, 1], change).show()


    ### SINGLE CHANGE: change present ###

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
        'gamma' : [0.1, 0.15],
        'beta'  : [0.15, 0.10]
    }

    X_change, Y_change = simulate(
        Model = SIR,
        parameters_guidance = parameters_sim,
        change_param_values=changing_params_sim,
        cpts=[45],
        T = 100,
        N = 100000)

    parameters_guidance = {
        "p_0"    : [0.99, 0.01, 0.0],
        "q"     : [0.0, 0.1, 0.0],
        "gamma" : True, 
        "beta"  : True 
    }

    # TODO ensure that when we run epic we are considering a non trivial epidemic (it did not die out)
    # change, model, cus = epic_single_change(Y_change, N =100000, Model = SIR, parameter_guidance = parameters_guidance, thres = 50, likelihood = lambda: PAL(n_grad_steps = 2000), verbose=True)
    change, model, stopping_t = epic(Y_change, 
                                     N =100000,
                                     Model = SIR, 
                                     parameter_guidance = parameters_guidance, 
                                     thres = 25, win_size=1, likelihood = lambda: PAL(n_grad_steps = 2000),
                                     first_iter=30, verbose=True, stop_at_first_change=True)
        
    change, model = epic_sequential_experimental(Y_change, N =100000, Model = SIR, parameter_guidance = parameters_guidance,
                                                  thres = 25, win_size=30, likelihood = lambda: PAL(n_grad_steps = 2000),verbose=True)
    change, model = epic_sequential_experimental(Y_change, N =100000, Model = SIR, parameter_guidance = parameters_guidance,
                                                  thres = 25, win_size=30, likelihood = lambda: PAL(n_grad_steps = 2000),verbose=True)


#    change, model = epic_sequential_experimental(Y_change, N =100000, pruning=True, Model = SIR, parameter_guidance = parameters_guidance, thres = 25, win_size=10, likelihood = lambda: PAL(n_grad_steps = 1000),verbose=True)

#     ### SINGLE CHANGE: change not present ###

#     # change in beta and gamma
#     parameters_sim = {
#         "p_0"    : [0.99, 0.01, 0.0],
#         "q"     : [0.0, 0.1, 0.0],
#         "gamma" : True,  # both gamma and 
#         "beta"  : True   # beta are changing, so both True
#     }

#     # this bit is just for the changing parameters that do not need to be estimated
#     # since they're given for the simulation
#     changing_params_sim = {
#         'gamma' : [0.1, 0.1],
#         'beta'  : [0.15, 0.15]
#     }

#     X_change, Y_change = simulate(
#         Model = SIR,
#         parameters_guidance = parameters_sim,
#         change_param_values=changing_params_sim,
#         cpts=[50],
#         T = 100,
#         N = 100000)

#     parameters_guidance = {
#         "p_0"    : [0.99, 0.01, 0.0],
#         "q"     : [0.0, 0.1, 0.0],
#         "gamma" : True, 
#         "beta"  : True 
#     }

#     # TODO ensure that when we run epic we are considering a non trivial epidemic (it did not die out)
#     change, model = epic_single_change(Y_change, N =100000, Model = SIR, parameter_guidance = parameters_guidance, thres = 50, likelihood = lambda: PAL(n_grad_steps = 2000), verbose=True)

#     print(change)

    ### CHANGE IN BOTH GAMMA AND BETA ###

    # # change in beta and gamma
    # parameters_sim = {
    #     "p_0"    : [0.99, 0.01, 0.0],
    #     "q"     : [[0.0, 0.1, 0.0],
    #                [0.0, 0.0, 0.1],
    #        	   [0.0, 0.0, 0.0]],
    #     "gamma" : True,  # both gamma and 
    #     "beta"  : True   # beta are changing, so both True
    # }

    # # this bit is just for the changing parameters that do not need to be estimated
    # # since they're given for the simulation
    # changing_params_sim = {
    #     'gamma' : [0.1, 0.15, .1],
    #     'beta'  : [0.15, 0.05, 0.5]
    # }

    # X_change, Y_change = simulate(
    #     Model = SIR_incidence,
    #     parameters_guidance = parameters_sim,
    #     change_param_values=changing_params_sim,
    #     cpts=[45, 100],
    #     T = 200,
    #     N = 100000)
 
    # # first test run of epic

    # parameters_guidance = {
    #     "p_0"   : [0.99, 0.01, 0.0],
    #     "q"     : [[0.0, 0.1, 0.0],
    #                [0.0, 0.0, 0.1],
    #        	   [0.0, 0.0, 0.0]],
    #     "gamma" : True, 
    #     "beta"  : True 
    # }

    # change, model = epic(Y_change, N =100000, Model = SIR_incidence, parameter_guidance = parameters_guidance, thres = 25, win_size=80, likelihood = lambda: PAL_incidence(n_grad_steps = 500))

    # print(change)
    # out_params = model.export_final_parameters()
    # print("beta est:", out_params['beta'])
    # print("gamma est:", out_params['gamma'])
    # plot_epidemic(Y_change[:, 0, 0, 1], change).show()
