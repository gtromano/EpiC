import tensorflow as tf
import tensorflow_probability as tfp

def K_SIR_poisson(N, beta, gamma, lambda_tm1):
    
    prob_SI = 1 - tf.math.exp(-tf.einsum("sp,sp->sp", beta, lambda_tm1[...,1]/N))
    prob_IR = 1 - tf.math.exp(-tf.einsum("sp,sp->sp", gamma, tf.ones(tf.shape(lambda_tm1[...,1]))))

    prob_SI = tf.expand_dims(prob_SI, axis = -1)
    prob_IR = tf.expand_dims(prob_IR, axis = -1)

    K_x_row_1 = tf.concat((             1 -  prob_SI  ,                   prob_SI  , tf.zeros(tf.shape(prob_SI)) ), axis = -1)
    K_x_row_2 = tf.concat((tf.zeros(tf.shape(prob_SI)),               1 - prob_IR  ,                   prob_IR   ), axis = -1)
    K_x_row_3 = tf.concat((tf.zeros(tf.shape(prob_SI)), tf.zeros(tf.shape(prob_SI)),  tf.ones(tf.shape(prob_SI)) ), axis = -1)

    return tf.stack((K_x_row_1, K_x_row_2, K_x_row_3), axis = -2)

def poisson_prediction(lambda_tm1, K_lambda_tm1):
    
    return tf.einsum("spi,spij->spj", lambda_tm1, K_lambda_tm1)

def poisson_update(lambda_t_tm1, q, y_t):
    
    lambda_t = y_t + (1 - q)*lambda_t_tm1

    poisson_parameters = q*lambda_t_tm1

    poisson_likelihood = y_t*tf.math.log(poisson_parameters + tf.where(poisson_parameters==0, tf.ones(tf.shape(poisson_parameters)), tf.zeros(tf.shape(poisson_parameters)))) - poisson_parameters # tfp.distributions.Poisson( rate = poisson_parameters)

    log_likelihood_increment = tf.reduce_sum(poisson_likelihood, axis = -1) #tf.reduce_sum(tf.math.log(poisson_likelihood.prob(y_t)), axis = -1)

    return lambda_t, log_likelihood_increment

@tf.function
def compartmental_model_PAL(N, p_0, beta, gamma, q, y_1t):

    T = tf.shape(y_1t)[0]

    lambda_0 = N*p_0
    initial_likelihood = tf.zeros(tf.shape(lambda_0)[:-1])

    def body(input, t):

        lambda_tm1, _ = input

        K_lambda_tm1 = K_SIR_poisson(N, beta[..., t], gamma, lambda_tm1)
        lambda_t_tm1 = poisson_prediction(lambda_tm1, K_lambda_tm1)

        y_t = y_1t[t,...]
        lambda_t, log_likelihood_increment = poisson_update(lambda_t_tm1, q, y_t)

        return lambda_t, log_likelihood_increment

    Lambda, LogLike = tf.scan(body, tf.range(0, T), initializer = (lambda_0, initial_likelihood))

    return tf.concat((tf.expand_dims(lambda_0, axis = 0), Lambda), axis = 0), LogLike