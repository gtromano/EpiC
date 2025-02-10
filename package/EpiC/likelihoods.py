import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp


# parent likelihood class
class Likelihood():
    def __init__(self) -> None:
        pass

class PAL(Likelihood):
    def __init__(self, is_prevalence=True, optimizer = lambda: tf.keras.optimizers.Adam(learning_rate=0.05), n_grad_steps = 3000) -> None:
                #  grad_threshold = 0.0001, param_threshold = 0.0001, loss_threshold = 0.0001, early_stop_counter = 200) -> None:
        super().__init__()
        self.optimizer = optimizer
        self.n_grad_steps = n_grad_steps
        if is_prevalence:
            self.evaluate = self.evaluate_prevalence
        else:
            self.evaluate = self.evaluate_incidence
            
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

            lambda_t, log_likelihood_increment = self.__poisson_update_prevalence(lambda_t_tm1, model.make_q_prevalence(), y[t,...])

            return lambda_t, log_likelihood_increment

        _, LogLike = tf.scan(body, tf.range(0, T), initializer = (lambda_0, initial_likelihood))

        return tf.reduce_sum(LogLike, axis =0)
    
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

            Lambda_t, log_likelihood_increment = self.__poisson_update_incidence(Lambda_t_tm1, model.make_q_incidence(), y[t,...])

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
        
        normalizer = -tf.reduce_sum(tfp.distributions.Poisson(rate = tf.where(y==0, 1e-5, y)).log_prob(y))

        with tf.GradientTape() as g:
            loss = -self.evaluate(model, y, cpts)/normalizer #/tf.cast(model.N, dtype = tf.float32)

        return loss, g.gradient(loss, [model.params[key] for key in keys_for_gradient])

    def optimise_params(self, model, y, cpts):

        # init of a new optimizer
        optimizer = self.optimizer()

        keys_for_gradient = model.change_par_keys + model.statio_par_keys

        for key in keys_for_gradient:
            model.params[key] = tf.Variable(model.params[key])
        
        loss_history = []


        # early_stop = False         ###   STUFF FOR ADAPTIVE STOPPING CRITERION
        # early_stop_counter = self.early_stop_counter ###   STUFF FOR ADAPTIVE STOPPING CRITERION
        iteration  = 0
        # while ((iteration<self.n_grad_steps) and (early_stop==False)): ###   STUFF FOR ADAPTIVE STOPPING CRITERION
        while (iteration<self.n_grad_steps):
                
            loss, gradients = self.compute_gradient(model, y, cpts)
            loss_history.append(loss)

        ###     STUFF FOR STORING GLOBAL MINIMUM OVER TIME ###            
        #     parameters_stacked_prev = tf.concat([model.params[keys_for_gradient[i]] if len(tf.shape(model.params[keys_for_gradient[i]]))>1 
        #                                     else tf.expand_dims(model.params[keys_for_gradient[i]], axis = -1) 
        #                                     for i in range(len(gradients))], axis = -1)
                        
        #     params_before = [model.params[key].copy() for key in keys_for_gradient]
            optimizer.apply_gradients(zip(gradients, [model.params[key] for key in keys_for_gradient]))
        

        ### ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~  ####
        ###                         STUFF FOR ADAPTIVE STOPPING CRITERION (DEPRECATED?)                                             ####

        #     parameters_stacked = tf.concat([model.params[keys_for_gradient[i]] if len(tf.shape(model.params[keys_for_gradient[i]]))>1 
        #                                     else tf.expand_dims(model.params[keys_for_gradient[i]], axis = -1) 
        #                                     for i in range(len(gradients))], axis = -1)
        # #     parameters_L2_norm = tf.sqrt(tf.reduce_sum(tf.math.pow(parameters_stacked - parameters_stacked_prev, 2), axis = -1))
        #     parameters_L1_norm = tf.reduce_sum(tf.math.abs(parameters_stacked - parameters_stacked_prev), axis = -1)
            
        #     gradients_stacked = tf.concat([gradients[i] if len(tf.shape(gradients[i]))>1 else tf.expand_dims(gradients[i], axis = -1) for i in range(len(gradients))], axis = -1)
        # #     gradients_L2_norm = tf.math.sqrt(tf.reduce_sum(tf.math.pow(gradients_stacked, 2), axis = -1))
        #     gradients_L1_norm = tf.reduce_sum(tf.math.abs(gradients_stacked), axis = -1)
            
        #     if iteration>0:
        #         is_gradient_low = tf.reduce_all(gradients_L1_norm<self.grad_threshold)
        #         is_loss_stable  = tf.reduce_all(tf.math.abs(loss_history[iteration]-loss_history[iteration-1])<self.loss_threshold)
        #         are_params_stable = tf.reduce_all(parameters_L1_norm<self.param_threshold)
                
        #         if (is_gradient_low and is_loss_stable and are_params_stable): 
        #             early_stop_counter = early_stop_counter -1
                    
        #         else:
        #             early_stop_counter = self.early_stop_counter
                    
        #         if early_stop_counter==0:
        #             early_stop = True
        ### ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ ####
                    
            iteration = iteration + 1

        return loss_history
    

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


