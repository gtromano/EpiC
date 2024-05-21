import tensorflow as tf

def GLR(tau_candidate, y_rw, likelihood, model):

    # TODO: This function will be our GLR, in the paper, line 5, something alongside the lines of:
    ### model.reset_param()
    # beta = beta*tf.ones((length_window, 1))  
    # p_0_multi   = tf.convert_to_tensor(p_0, dtype = tf.float32)*tf.ones((length_window, 1))
    # gamma_multi = tf.convert_to_tensor(gamma, dtype = tf.float32)*tf.ones((length_window))
    # q_multi     = tf.convert_to_tensor(q, dtype = tf.float32)*tf.ones((length_window, 1))
    ###
    #tau_candidate, Q, beta, beta_no_chage = PAL_glr(tau_candidate, beta, y_1t[0:(right_window),...], N, p_0_multi, gamma_multi, q_multi, n_grad_iterations)
    pass

def epic(y, N, Model = SIR, parameter_guidance = parameters_guidance, thres = 9999, win_size, likelihood = PAL):

    T = tf.shape(y)[0]

    tau  = []

    model = Model(parameter_guidance, N, "estimate")

    # randomly initialize all parameters to be estimated
    model.init_unknown_parameters()


    left_window = 0
    right_window = win_size
    length_window = win_size

    while right_window < T:

        if len(tau) == 0:
        
            # here we find the first change
            tau_candidate = tf.expand_dims(tf.cast(tf.linspace(1, length_window, length_window), dtype = tf.int32), axis =1)

        else:

            # here we find the next
            tau_candidate = tf.concat((tf.expand_dims(tau, axis = 0)*tf.ones((length_window, 1), dtype = tf.int32),  
                                       tf.expand_dims(tf.cast(tf.linspace(left_window + 1, right_window, length_window), dtype = tf.int32), axis =1)), axis = 1)

        Q, iteration_params = GLR(tau_candidate, y[0:(right_window),...], optimizer, model)

        if Q > thres:
            tau  = tau_candidate           
            model.accept_change(iteration_params)
            left_window   = tau_candidate[-1]
            right_window  = tau_candidate[-1] + win_size
            length_window = win_size

        else:
            right_window += win_size
            length_window += win_size
            model.reject_change(iteration_params)
                
    return tau, model.summarise()


if __name__ == "__main__":

    parameters_guidance = {
        "p_0"    : [0.99, 0.01, 0.0],
        "q"     : [0.0, 0.1, 0.0],
        "gamma" : True,  # both gamma and 
        "beta"  : True   # beta are changing, so both True
    }
    
    epic(y, Model = SIR, parameter_guidance = parameters_guidance, thres = 123, 50, likelihood = PAL)



    parameters_guidance = {
        "p_0"    : [0.99, 0.01, 0.0],
        "q"     : False,
        "gamma" : True,  
        "beta"  : True 
    }
    
    epic(y, Model = SIR, parameter_guidance = parameters_guidance, thres = 123, 50, likelihood = PAL)