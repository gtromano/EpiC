import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp


# parent likelihood class
class Likelihood():
    def __init__(self) -> None:
        pass

class PAL(Likelihood):
    def __init__(self, is_prevalence=True, optimizer = lambda: tf.keras.optimizers.Adam(learning_rate=0.05), n_grad_steps = 3000, checkpoint = 50, verbose = False) -> None:
                #  grad_threshold = 0.0001, param_threshold = 0.0001, loss_threshold = 0.0001, early_stop_counter = 200) -> None:
        super().__init__()
        self.optimizer = optimizer
        self.n_grad_steps = n_grad_steps
        self.checkpoint = checkpoint
        self.verbose = verbose
        if is_prevalence:
            self.evaluate = self.evaluate_prevalence
            self.evaluate_with_output = self.evaluate_with_output_prevalence
        else:
            self.evaluate = self.evaluate_incidence
            # self.evaluate_with_output = self.evaluate_with_output_incidence
            
        # self.grad_threshold  = grad_threshold
        # self.param_threshold = param_threshold
        # self.loss_threshold = loss_threshold
        # self.early_stop_counter = early_stop_counter
    
    # TODO: enforce that model is typed as Model
    def evaluate_prevalence(self, model, y, cpts):

        T = tf.shape(y)[0]
        
        if not model.is_prevalence:
            raise KeyError("The model is an incidence model. Please call PAL with argument is_prevalence=False")

        lambda_0 = model.N * model.make_p_0()
        initial_likelihood = tf.zeros(tf.shape(lambda_0)[:-1])

        def body(input, t):

            lambda_tm1, _ = input

            K_lambda_tm1 = model.make_K(lambda_tm1, t, T, cpts)
            lambda_t_tm1 = self.__poisson_prediction_prevalence(lambda_tm1, K_lambda_tm1)

            lambda_t, log_likelihood_increment = self.__poisson_update_prevalence(lambda_t_tm1, model.make_q_prevalence(t, T, cpts), y[t,...])

            return lambda_t, log_likelihood_increment

        _, LogLike = tf.scan(body, tf.range(0, T), initializer = (lambda_0, initial_likelihood))

        return tf.reduce_sum(LogLike, axis =0)
    
    def evaluate_with_output_prevalence(self, model, y, cpts):

        T = tf.shape(y)[0]
        
        if not model.is_prevalence:
            raise KeyError("The model is an incidence model. Please call PAL with argument is_prevalence=False")

        lambda_0 = model.N * model.make_p_0()
        initial_likelihood = tf.zeros(tf.shape(lambda_0)[:-1])

        def body(input, t):

            lambda_tm1, _, _, _ = input

            K_lambda_tm1 = model.make_K(lambda_tm1, t, T, cpts)
            lambda_t_tm1 = self.__poisson_prediction_prevalence(lambda_tm1, K_lambda_tm1)

            lambda_t_tm1, lambda_t, mu_t, log_likelihood_increment = self.__poisson_update_prevalence_with_output(lambda_t_tm1, model.make_q_prevalence(t, T, cpts), y[t,...])

            return lambda_t_tm1, lambda_t, mu_t, log_likelihood_increment

        Lambda_tm1, Lambda, Mu, Log_Likelihood_Increments = tf.scan(body, tf.range(0, T), initializer = (lambda_0, tf.zeros(tf.shape(lambda_0)), tf.zeros(tf.shape(lambda_0)), initial_likelihood))

        return Lambda_tm1, Lambda, Mu, Log_Likelihood_Increments
    
    # TODO we want to add in-sample and out-of-sample prediction, these can be a modified version of evalute 
    # where u run the same thing up to T and then you just do blind _prediction
    
    def __poisson_prediction_prevalence(self, lambda_tm1, K_lambda_tm1):
        return tf.einsum("pi,pij->pj", lambda_tm1, K_lambda_tm1)
    
    def __poisson_update_prevalence(self, lambda_t_tm1, q, y_t):
        
        lambda_t = y_t + (1 - q)*lambda_t_tm1

        mu_t = q*lambda_t_tm1

        mask = tf.cast(tf.logical_and(y_t==0, mu_t==0), dtype = tf.float32)

        poisson_loglikelihood = tfp.distributions.Poisson( rate = mu_t + mask).log_prob(y_t) + mask 

        loglikelihood_increment = tf.reduce_sum(poisson_loglikelihood, axis = -1)

        return lambda_t, loglikelihood_increment
    
    def __poisson_update_prevalence_with_output(self, lambda_t_tm1, q, y_t):
        
        lambda_t = y_t + (1 - q)*lambda_t_tm1

        mu_t = q*lambda_t_tm1

        mask = tf.cast(tf.logical_and(y_t==0, mu_t==0), dtype = tf.float32)

        poisson_loglikelihood = tfp.distributions.Poisson( rate = mu_t + mask).log_prob(y_t) + mask 

        loglikelihood_increment = tf.reduce_sum(poisson_loglikelihood, axis = -1)

        return lambda_t_tm1, lambda_t, mu_t, loglikelihood_increment
    
    # TODO: enforce that model is typed as Model
    def evaluate_incidence(self, model, y, cpts):

        T = tf.shape(y)[0]

        if model.is_prevalence:
            raise KeyError("The model is a prevalence model. Please call PAL with argument is_prevalence=True.")

        Lambda_0 = tf.linalg.diag(model.N * model.make_p_0())
        initial_likelihood = tf.zeros(tf.shape(Lambda_0)[:-2])

        def body(input, t):

            Lambda_tm1, _ = input

            lambda_tm1 = tf.reduce_sum(Lambda_tm1, axis = -2)
            K_lambda_tm1 = model.make_K(lambda_tm1, t, T, cpts)
            Lambda_t_tm1 = self.__poisson_prediction_incidence(Lambda_tm1, K_lambda_tm1)

            Lambda_t, log_likelihood_increment = self.__poisson_update_incidence(Lambda_t_tm1, model.make_q_incidence(t, T, cpts), y[t,...])

            return Lambda_t, log_likelihood_increment

        _, LogLike = tf.scan(body, tf.range(0, T), initializer = (Lambda_0, initial_likelihood))

        return tf.reduce_sum(LogLike, axis =0)
    
    # TODO we want to add in-sample and out-of-sample prediction, these can be a modified version of evalute 
    # where u run the same thing up to T and then you just do blind _prediction
    
    def __poisson_prediction_incidence(self, Lambda_tm1, K_lambda_tm1):
        
        lambda_tm1 = tf.reduce_sum(Lambda_tm1, axis = -2)
        return tf.einsum("pi,pij->pij", lambda_tm1, K_lambda_tm1)
    
    def __poisson_update_incidence(self, Lambda_t_tm1, q, y_t):
        
        Lambda_t = y_t + (1 - q)*Lambda_t_tm1

        mu_t = q*Lambda_t_tm1

        mask = tf.cast(tf.logical_and(y_t==0, mu_t==0), dtype = tf.float32)

        poisson_loglikelihood = tfp.distributions.Poisson( rate = mu_t + mask).log_prob(y_t) + mask 

        loglikelihood_increment = tf.reduce_sum(poisson_loglikelihood, axis = [-2, -1])

        return Lambda_t, loglikelihood_increment
    
    # added reduce retracing here
    @tf.function(jit_compile=True, reduce_retracing=True)
    def compute_gradient(self, model, y, cpts):

        keys_for_gradient = model.change_par_keys + model.statio_par_keys

        # think about a way to normalize the likelihood
        # max_per_compartment = tf.cast(model.N, tf.float32)/tf.cast(tf.shape(y)[-1], tf.float32)
        # Time = tf.cast(tf.shape(y)[0], tf.float32)
        # normalizer = -Time*tf.cast(tf.shape(y)[-1], tf.float32)*tfp.distributions.Poisson(rate = max_per_compartment).log_prob(max_per_compartment)
        
        # normalizer = -tf.reduce_sum(tfp.distributions.Poisson(rate = tf.where(y==0, 1e-5, y)).log_prob(y))

        with tf.GradientTape() as g:
            loss = -self.evaluate(model, y, cpts)#/normalizer #/tf.cast(model.N, dtype = tf.float32)

        return loss, g.gradient(loss, [model.params[key] for key in keys_for_gradient])

    def optimise_params(self, model, y, cpts):

        # init of a new optimizer
        optimizer = self.optimizer()

        keys_for_gradient = model.change_par_keys + model.statio_par_keys

        for key in keys_for_gradient:
            model.params[key] = tf.Variable(model.params[key])
        
        all_steps_loss_history = []
        loss, gradients = self.compute_gradient(model, y, cpts)
        loss_history = tf.expand_dims(loss, axis =0)

        all_steps_loss_history.append(loss)
        
        parameters_table_history = {key:tf.expand_dims(tf.identity(model.params[key]), axis = 0) for key in keys_for_gradient} 

        iteration  = 0
        while (iteration<self.n_grad_steps):

            optimizer.apply_gradients(zip(gradients, [model.params[key] for key in keys_for_gradient]))
            
            loss, gradients = self.compute_gradient(model, y, cpts)
            all_steps_loss_history.append(loss)
                    
            iteration = iteration + 1
            
            if iteration % self.checkpoint==0:

                if self.verbose:
                    print(iteration)
                
                params_dict_copy = {key:tf.expand_dims(tf.identity(model.params[key]), axis = 0) for key in keys_for_gradient}
                
		# first dimension history, second dimension splits and third left-right
                parameters_table_history = {key: tf.concat((parameters_table_history[key], params_dict_copy[key]), axis = 0) for key in keys_for_gradient}
                
                loss_history = tf.concat((loss_history, tf.expand_dims(loss, axis =0)), axis = 0)
        
        n_splits = tf.shape(loss_history)[-1]
        index_best_lost = tf.math.argmin(loss_history, axis =0)
        index_best_lost_nd = tf.stack((index_best_lost, tf.cast(tf.linspace(0, n_splits-1, n_splits), tf.int64)), axis = 1 )
        
        for key in keys_for_gradient:
         
            model.params[key] = tf.gather_nd(parameters_table_history[key], index_best_lost_nd) 

        return loss_history, parameters_table_history
    

if __name__ == "__main__":
    from model import SIR, SEIR
    from simulate import simulate

    ### CHANGE IN BOTH GAMMA AND BETA with INCIDENCE DATA###

    ### trying to recreate the simulation with just the changing beta
    parameters_sim = {
        "p_0"    : [0.99, 0.01, 0.0],
        "q"     : [[0.0, 0.1, 0.0],
                   [0.0, 0.0, 0.1],
           	   [0.0, 0.0, 0.0]],
        "gamma" : True,  # both gamma and 
        "beta"  : True   # beta are changing, so both True
    }

    # this bit is just for the changing parameters that do not need to be estimated
    # since they're given for the simulation
    changing_params_sim = {
        "gamma" :[.1, 0.15, .1],
        "beta" :[.2, .1, .5]
    }

    X_change, Y_change = simulate(
        Model = SIR,
        is_prevalence=False,
        parameters_guidance = parameters_sim,
        change_param_values=changing_params_sim,
        cpts=[30, 100],
        T = 200,
        N = 100000)
    
#     import pandas as pd
#     import plotnine as p
#     import time
    import matplotlib.pyplot as plt

    plt.plot(Y_change[:,0,0,1], color = "red")
    plt.plot(Y_change[:,0,1,2], color = "orange")
    plt.show()

#     df = pd.DataFrame({"time_steps": np.arange(1, 201), "Y_change_SI": Y_change[:, 0, 0, 1]})
#     print(
#         p.ggplot(df, p.aes(x="time_steps", y="Y_change"))
#         + p.geom_line(color="red")
#         + p.labs(title="", x="Time Steps", y="Y Change")
#         + p.theme_bw()  
#     )

    ### new model 
    parameters_sim = {
        "p_0"    : [0.99, 0.01, 0.0],
        "q"     : [[0.0, 0.1, 0.0],
                   [0.0, 0.0, 0.1],
           	   [0.0, 0.0, 0.0]],
        "gamma" : True,  # both gamma and 
        "beta"  : True   # beta are changing, so both True
    }

    # this bit is just for the changing parameters that do not need to be estimated
    # since they're given for the simulation
    test_params_keys = {
        "gamma" :[.3, 0.5, .05],  # SHIT PARAMETERS TO GET A BAD FIT
        "beta" :[.2, .5, .05]     # SHIT PARAMETERS TO GET A BAD FIT
    }

    # creating a new model for the simulation
    new_model = SIR(parameters_guidance=parameters_sim, N=10000, change_param_values = test_params_keys, is_prevalence=False)
    # new_model.known_params_init()
    cpts = tf.convert_to_tensor(np.array([[30, 100]]), dtype = tf.int32)

    my_pal = PAL(is_prevalence=False)
    initial_PAL = my_pal.evaluate(new_model, Y_change, cpts)

    my_loss = my_pal.optimise_params(new_model, Y_change, cpts)

    plt.plot(my_loss)
    plt.show()

    plt.plot(tf.stack(my_loss[-200:], axis = 0))
    plt.show()

    print("Real:", changing_params_sim["gamma"])
    print(tf.exp(new_model.params['gamma']))
    print("Real:", changing_params_sim["beta"])
    print(tf.exp(new_model.params['beta']))


