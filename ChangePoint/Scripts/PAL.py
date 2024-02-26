import tensorflow as tf
import tensorflow_probability as tfp

def poisson_prediction(lambda_tm1, K_lambda_tm1):
    
    return tf.einsum("pi,pij->pj", lambda_tm1, K_lambda_tm1)

def poisson_update(lambda_t_tm1, q, y_t):
    
    lambda_t = y_t + (1 - q)*lambda_t_tm1

    poisson_parameters = q*lambda_t_tm1

    poisson_likelihood = tfp.distributions.Poisson( rate = poisson_parameters).log_prob(y_t)

    log_likelihood_increment = tf.reduce_sum(poisson_likelihood, axis = -1)

    return lambda_t, log_likelihood_increment

@tf.function
def compartmental_model_PAL(N, p_0, cpts, betas, gamma, q, y_1t):

    beta_change = tf_generate_piecewise_signal(T, cpts, betas)

    T = tf.shape(y_1t)[0]

    lambda_0 = N*p_0
    initial_likelihood = tf.zeros(tf.shape(lambda_0)[:-1])

    def body(input, t):

        lambda_tm1, _ = input

        K_lambda_tm1 = K_SIR(beta_change[..., t], gamma, lambda_tm1)
        lambda_t_tm1 = poisson_prediction(lambda_tm1, K_lambda_tm1)

        y_t = y_1t[t,...]
        lambda_t, log_likelihood_increment = poisson_update(lambda_t_tm1, q, y_t)

        return lambda_t, log_likelihood_increment

    Lambda, LogLike = tf.scan(body, tf.range(0, T), initializer = (lambda_0, initial_likelihood))

    return tf.concat((tf.expand_dims(lambda_0, axis = 0), Lambda), axis = 0), LogLike