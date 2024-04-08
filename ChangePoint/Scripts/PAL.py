import tensorflow as tf
import tensorflow_probability as tfp

def poisson_prediction(lambda_tm1, K_lambda_tm1):
    
    return tf.einsum("pi,pij->pj", lambda_tm1, K_lambda_tm1)

def poisson_update(lambda_t_tm1, q, y_t):
    
    lambda_t = y_t + (1 - q)*lambda_t_tm1

    mu_t = q*lambda_t_tm1

    mask = tf.cast(tf.logical_and(y_t==0, mu_t==0), dtype = tf.float32)

    poisson_loglikelihood = tfp.distributions.Poisson( rate = mu_t + mask).log_prob(y_t) + mask 

    loglikelihood_increment = tf.reduce_sum(poisson_loglikelihood, axis = -1)

    return lambda_t, loglikelihood_increment

# PAL(cpts, y_1t, model, n_side_iterations)
@tf.function
def PAL(N, p_0, cpts, betas, gamma, q, y_1t):
    
    T = tf.shape(y_1t)[0]

    lambda_0 = N*p_0
    initial_likelihood = tf.zeros(tf.shape(lambda_0)[:-1])

    def body(input, t):

        lambda_tm1, _ = input

        beta_t = choose_beta(t, cpts, betas, T)

        # model.K() # call the parameters by self.beta etc etc
        K_lambda_tm1 = K_SIR(beta_t, gamma, lambda_tm1)
        lambda_t_tm1 = poisson_prediction(lambda_tm1, K_lambda_tm1)

        y_t = y_1t[t,...]
        lambda_t, log_likelihood_increment = poisson_update(lambda_t_tm1, q, y_t)

        return lambda_t, log_likelihood_increment

    _, LogLike = tf.scan(body, tf.range(0, T), initializer = (lambda_0, initial_likelihood))

    return tf.reduce_sum(LogLike, axis =0)

@tf.function(jit_compile=True)
def grad_lossPAL(N, p_0, cpts, log_betas_grad, gamma, q, y_1t):

    with tf.GradientTape() as tape:

        betas_grad = tf.math.exp(log_betas_grad)

        loglikelihood = -PAL(N, p_0, cpts, betas_grad, gamma, q, y_1t)

    return tape.gradient(loglikelihood, log_betas_grad)

#  return tape.gradient(loglikelihood, [log_params_grad[key] for key in changing_par_keys])


def PAL_sampling(n):

    return tfp.distributions.Uniform(low = 0.0, high = 1.0).sample((1, n))

def PAL_glr(tau, beta, y_1t, N, p_0, gamma, q, n_grad_iterations):

    log_beta = tf.Variable(tf.math.log(beta))

    optimizer = tf.keras.optimizers.Adam(learning_rate=0.1)
#    optimizer = tf.keras.optimizers.SGD(learning_rate=0.1)
    
    for iteration in range(n_grad_iterations):
        grad_log_betas_grad = grad_lossPAL(N, p_0, tau, log_beta, gamma, q, y_1t)
        optimizer.apply_gradients(zip([grad_log_betas_grad], [log_beta]))

    log_likelihood = PAL(N, p_0, tau, tf.math.exp(log_beta), gamma, q, y_1t)

    index_hat = tf.math.argmax(-(log_likelihood[-1] - log_likelihood))

    log_likelihood = PAL(N, p_0, tau, tf.math.exp(log_beta), gamma, q, y_1t)
    Q              = -(log_likelihood[-1] - log_likelihood)

    index_hat = tf.math.argmax(Q)
    tau_max   = tau[index_hat,:]
    Q_max     = Q[index_hat]
    beta_max  = tf.math.exp(log_beta[index_hat,:])
    
    return tau_max, Q_max, beta_max, tf.math.exp(log_beta[-1,:])


# epic(y, model, thres = model.estimate_thres(), win_size, n_grad_iteration, optmizer = PAL)
def epic(y_1t, N, p_0, gamma, q, thres, win_size, n_grad_iterations):

    T = tf.shape(y_1t)[0]

    tau  = []

    # for any param, param = model.sampling(...)
    beta = PAL_sampling(2)

    left_window = 0
    right_window = win_size
    length_window = win_size

    while right_window < T:      

        # model.glr()
        ### model.reset_param()
        beta = beta*tf.ones((length_window, 1))  

        p_0_multi   = tf.convert_to_tensor(p_0, dtype = tf.float32)*tf.ones((length_window, 1))
        gamma_multi = tf.convert_to_tensor(gamma, dtype = tf.float32)*tf.ones((length_window))
        q_multi     = tf.convert_to_tensor(q, dtype = tf.float32)*tf.ones((length_window, 1))
        ### 

        if len(tau) == 0:
        
            # here we find the first change
            tau_candidate = tf.expand_dims(tf.cast(tf.linspace(1, length_window, length_window), dtype = tf.int32), axis =1)

        else:

            # here we find the next
            tau_candidate = tf.concat((tf.expand_dims(tau, axis = 0)*tf.ones((length_window, 1), dtype = tf.int32),  
                                       tf.expand_dims(tf.cast(tf.linspace(left_window + 1, right_window, length_window), dtype = tf.int32), axis =1)), axis = 1)

        tau_candidate, Q, beta, beta_no_chage = PAL_glr(tau_candidate, beta, y_1t[0:(right_window),...], N, p_0_multi, gamma_multi, q_multi, n_grad_iterations)
        #

        print("Current test statistics", Q.numpy())

        if Q > thres:
            ### model.accept_change()
            tau  = tau_candidate           
            beta = tf.concat((beta, beta[-1:]), axis = 0)
            beta_no_chage = beta
            ### 

            left_window   = tau_candidate[-1]
            right_window  = tau_candidate[-1] + win_size
            length_window = win_size

        else:
        #     beta = beta_no_chage TODO
            right_window += win_size
            length_window += win_size
                
    return tau, beta_no_chage[:-1]

##########################################################################################
##########################################################################################
##########################################################################################
##########################################################################################

def PAL_glr_0(y_1t, N, p_0, gamma, q, w, n_grad_iterations):
    
    tau_it          = tf.expand_dims(tf.cast(tf.linspace(1, w, w), dtype = tf.int32), axis =1)
    betas_multi     = tfp.distributions.Uniform(low = 0.0, high = 1.0).sample((w, tf.shape(tau_it)[1]+1))
    log_betas_multi = tf.Variable(tf.math.log(betas_multi))

    p_0_multi = tf.convert_to_tensor(p_0, dtype = tf.float32)*tf.ones((w, 1))
    gamma_multi = tf.convert_to_tensor(gamma, dtype = tf.float32)*tf.ones((w))
    q_multi = tf.convert_to_tensor(q, dtype = tf.float32)*tf.ones((w, 1))

    optimizer = tf.keras.optimizers.Adam(learning_rate=0.1)
 #   optimizer = tf.keras.optimizers.SGD(learning_rate=0.1)


    for iteration in range(n_grad_iterations):
        grad_log_betas_grad = grad_lossPAL(N, p_0_multi, tau_it, log_betas_multi, gamma_multi, q_multi, y_1t[0:w,...])
        optimizer.apply_gradients(zip([grad_log_betas_grad], [log_betas_multi]))

    log_likelihood = PAL(N, p_0_multi, tau_it, tf.math.exp(log_betas_multi), gamma_multi, q_multi, y_1t[0:w,...])

    index_hat = tf.math.argmax(-(log_likelihood[-1] - log_likelihood))

    log_likelihood = PAL(N, p_0_multi, tau_it, tf.math.exp(log_betas_multi), gamma_multi, q_multi, y_1t[0:w,...])
    Q              = -(log_likelihood[-1] - log_likelihood)

    index_hat = tf.math.argmax(Q)
    tau_max   = tau_it[index_hat,:]
    Q_max     = Q[index_hat]
    beta_max  = tf.math.exp(log_betas_multi[index_hat,:])

    return tau_max, Q_max, beta_max

def PAL_glr_t(y_1t, N, p_0, gamma, q, tau_itm1, beta_itm1, Ts, w, n_grad_iterations):
    
    tau_it          = tf.concat((tf.expand_dims(tau_itm1, axis = 0)*tf.ones((w,1), dtype = tf.int32),  
                                 tf.expand_dims(tf.cast(tf.linspace(Ts + 1, Ts + w, w), dtype = tf.int32), axis =1)), axis = 1)
    betas_multi     = tf.expand_dims(tf.concat((beta_itm1, beta_itm1[-1:]), axis =0), axis = 0)*tf.ones((w, tf.shape(tau_it)[1]+1), dtype = tf.float32)
    log_betas_multi = tf.Variable(tf.math.log(betas_multi))

    p_0_multi = tf.convert_to_tensor(p_0, dtype = tf.float32)*tf.ones((w, 1))
    gamma_multi = tf.convert_to_tensor(gamma, dtype = tf.float32)*tf.ones((w))
    q_multi = tf.convert_to_tensor(q, dtype = tf.float32)*tf.ones((w, 1))

    optimizer = tf.keras.optimizers.Adam(learning_rate=0.1)
#    optimizer = tf.keras.optimizers.SGD(learning_rate=0.1)


    for iteration in range(n_grad_iterations):
        grad_log_betas_grad = grad_lossPAL(N, p_0_multi, tau_it, log_betas_multi, gamma_multi, q_multi, y_1t[0:(Ts + w),...])
        optimizer.apply_gradients(zip([grad_log_betas_grad], [log_betas_multi]))

    log_likelihood = PAL(N, p_0_multi, tau_it, tf.math.exp(log_betas_multi), gamma_multi, q_multi, y_1t[0:(Ts + w),...])

    index_hat = tf.math.argmax(-(log_likelihood[-1] - log_likelihood))

    log_likelihood = PAL(N, p_0_multi, tau_it, tf.math.exp(log_betas_multi), gamma_multi, q_multi, y_1t[0:(Ts + w),...])
    Q              = -(log_likelihood[-1] - log_likelihood)

    index_hat = tf.math.argmax(Q)
    tau_max   = tau_it[index_hat,:]
    Q_max     = Q[index_hat]
    beta_max  = tf.math.exp(log_betas_multi[index_hat,:])
    
    return tau_max, Q_max, beta_max

def epic_OLD(y_1t, N, p_0, gamma, q, quant, w, n_grad_iterations):

    T = tf.shape(y_1t)[0]

    it = 1
    print("##################################")
    print("Looking for the first change point")

    tau_0, Q_0, beta_0 = PAL_glr_0(y_1t, N, p_0, gamma, q, it*w, n_grad_iterations)
    print("Current test statistics", Q_0.numpy())

    while Q_0<threshold and it*w<T:

        it = it + 1 
        tau_0, Q_0, beta_0 = PAL_glr_0(y_1t, N, p_0, gamma, q, it*w, n_grad_iterations)
        print("Current test statistics", Q_0.numpy())

    tau_it, beta_it = tau_0, beta_0
    Q_it = 0*Q_0 # TODO: chekc if it makes the difference

    while it*w<T:
        tau_itm1, beta_itm1 = tau_it, beta_it
        Q_it = 0*Q_it

        print("##################################")
        print("Looking for the next change point")

        tau_it, Q_it, beta_it = PAL_glr_t(y_1t, N, p_0, gamma, q, tau_itm1, beta_itm1, it*w, w, n_grad_iterations)
        print("Current test statistics", Q_it.numpy())

        while Q_it<threshold and it*w<T:    

            it = it + 1 
            tau_it, Q_it, beta_it = PAL_glr_t(y_1t, N, p_0, gamma, q, tau_itm1, beta_itm1, it*w, w, n_grad_iterations)
            print("Current test statistics", Q_it.numpy())

    if Q_it<threshold:

        tau_it, beta_it = tau_it[:-1], beta_it[:-1]

    log_likelihood = PAL(N, p_0, tf.expand_dims(tau_it, axis = 0), tf.expand_dims(beta_it, axis = 0), gamma, q, y_1t)

    return tau_it, beta_it, log_likelihood
    