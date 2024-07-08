import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp


# parent likelihood class
class Likelihood():
    def __init__(self) -> None:
        pass

class PAL(Likelihood):
    def __init__(self, optimizer = lambda: tf.keras.optimizers.Adam(learning_rate=0.1), n_grad_steps = 2000) -> None:
        super().__init__()
        self.optimizer = optimizer
        self.n_grad_steps = n_grad_steps
    
    # TODO: enforce that model is typed as Model
    def evaluate(self, model, y, cpts):

        T = tf.shape(y)[0]
        
        lambda_0 = model.N * tf.math.sigmoid(model.params["p_0"])
        initial_likelihood = tf.zeros(tf.shape(lambda_0)[:-1])

        def body(input, t):

            lambda_tm1, _ = input

            K_lambda_tm1 = model.make_K(lambda_tm1, t, T, cpts)
            lambda_t_tm1 = self.__poisson_prediction(lambda_tm1, K_lambda_tm1)

            lambda_t, log_likelihood_increment = self.__poisson_update(lambda_t_tm1, tf.math.sigmoid(model.params["q"]), y[t,...])

            return lambda_t, log_likelihood_increment

        _, LogLike = tf.scan(body, tf.range(0, T), initializer = (lambda_0, initial_likelihood))

        return tf.reduce_sum(LogLike, axis =0)
    
    # TODO we want to add in-sample and out-of-sample prediction, these can be a modified version of evalute 
    # where u run the same thing up to T and then you just do blind _prediction
    
    def __poisson_prediction(self, lambda_tm1, K_lambda_tm1):
        return tf.einsum("pi,pij->pj", lambda_tm1, K_lambda_tm1)
    
    def __poisson_update(self, lambda_t_tm1, q, y_t):
        
        lambda_t = y_t + (1 - q)*lambda_t_tm1

        mu_t = q*lambda_t_tm1

        mask = tf.cast(tf.logical_and(y_t==0, mu_t==0), dtype = tf.float32)

        poisson_loglikelihood = tfp.distributions.Poisson( rate = mu_t + mask).log_prob(y_t) + mask 

        loglikelihood_increment = tf.reduce_sum(poisson_loglikelihood, axis = -1)

        return lambda_t, loglikelihood_increment

    # added reduce retracing here
    @tf.function(jit_compile=True, reduce_retracing=True)
    def __compute_gradient(self, model, y, cpts):

        keys_for_gradient = model.change_par_keys + model.statio_par_keys

        with tf.GradientTape() as g:
            loss = -self.evaluate(model, y, cpts)

        return loss, g.gradient(loss, [model.params[key] for key in keys_for_gradient])

    def optimise_params(self, model, y, cpts):

        # init of a new optimizer
        optimizer = self.optimizer()

        keys_for_gradient = model.change_par_keys + model.statio_par_keys

        for key in keys_for_gradient:
            model.params[key] = tf.Variable(model.params[key])
        
        loss_history = []

        for iteration in range(self.n_grad_steps):
            loss, gradients = self.__compute_gradient(model, y, cpts)
            loss_history.append(loss)
            optimizer.apply_gradients(zip(gradients, [model.params[key] for key in keys_for_gradient]))

        return loss_history
    

class PAL_incidence(Likelihood):
    def __init__(self, optimizer = lambda: tf.keras.optimizers.Adam(learning_rate=0.1), n_grad_steps = 500) -> None:
        super().__init__()
        self.optimizer = optimizer
        self.n_grad_steps = n_grad_steps
    
    # TODO: enforce that model is typed as Model
    def evaluate(self, model, y, cpts):

        T = tf.shape(y)[0]
        
        Lambda_0 = tf.linalg.diag(model.N * tf.math.sigmoid(model.params["p_0"]))
        initial_likelihood = tf.zeros(tf.shape(Lambda_0)[:-2])

        def body(input, t):

            Lambda_tm1, _ = input

            K_lambda_tm1 = model.make_K(Lambda_tm1, t, T, cpts)
            Lambda_t_tm1 = self.__poisson_prediction(Lambda_tm1, K_lambda_tm1)

            Lambda_t, log_likelihood_increment = self.__poisson_update(Lambda_t_tm1, tf.math.sigmoid(model.params["q"]), y[t,...])

            return Lambda_t, log_likelihood_increment

        _, LogLike = tf.scan(body, tf.range(0, T), initializer = (Lambda_0, initial_likelihood))

        return tf.reduce_sum(LogLike, axis =0)
    
    # TODO we want to add in-sample and out-of-sample prediction, these can be a modified version of evalute 
    # where u run the same thing up to T and then you just do blind _prediction
    
    def __poisson_prediction(self, Lambda_tm1, K_lambda_tm1):
        
        lambda_tm1 = tf.reduce_sum(Lambda_tm1, axis = -2)
        return tf.einsum("pi,pij->pij", lambda_tm1, K_lambda_tm1)
    
    def __poisson_update(self, Lambda_t_tm1, q, y_t):
        
        Lambda_t = y_t + (1 - q)*Lambda_t_tm1

        mu_t = q*Lambda_t_tm1

        mask = tf.cast(tf.logical_and(y_t==0, mu_t==0), dtype = tf.float32)

        poisson_loglikelihood = tfp.distributions.Poisson( rate = mu_t + mask).log_prob(y_t) + mask 

        loglikelihood_increment = tf.reduce_sum(poisson_loglikelihood, axis = [-2, -1])

        return Lambda_t, loglikelihood_increment

    # added reduce retracing here
    @tf.function(jit_compile=True, reduce_retracing=True)
    def __compute_gradient(self, model, y, cpts):

        keys_for_gradient = model.change_par_keys + model.statio_par_keys

        with tf.GradientTape() as g:
            loss = -self.evaluate(model, y, cpts)

        return loss, g.gradient(loss, [model.params[key] for key in keys_for_gradient])

    def optimise_params(self, model, y, cpts):

        # init of a new optimizer
        optimizer = self.optimizer()

        keys_for_gradient = model.change_par_keys + model.statio_par_keys

        for key in keys_for_gradient:
            model.params[key] = tf.Variable(model.params[key])
        
        loss_history = []

        for iteration in range(self.n_grad_steps):
            loss, gradients = self.__compute_gradient(model, y, cpts)
            loss_history.append(loss)
            optimizer.apply_gradients(zip(gradients, [model.params[key] for key in keys_for_gradient]))

        return loss_history

if __name__ == "__main__":
    from model import SIR, SIR_incidence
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
        Model = SIR_incidence,
        parameters_guidance = parameters_sim,
        change_param_values=changing_params_sim,
        cpts=[30, 100],
        T = 200,
        N = 10000)
    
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
    new_model = SIR_incidence(parameters_guidance=parameters_sim, N=10000, change_param_values = test_params_keys)
    # new_model.known_params_init()
    cpts = tf.convert_to_tensor(np.array([[30, 100]]), dtype = tf.int32)

    my_pal = PAL_incidence()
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

    ### CHANGE IN BOTH GAMMA AND BETA ###

    ### trying to recreate the simulation with just the changing beta
    parameters_sim = {
        "p_0"    : [0.99, 0.01, 0.0],
        "q"     : [0.0, 0.1, 0.0],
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
        parameters_guidance = parameters_sim,
        change_param_values=changing_params_sim,
        cpts=[30, 100],
        T = 200,
        N = 10000)
    

    import pandas as pd
    import plotnine as p
    import time
    import matplotlib.pyplot as plt

    df = pd.DataFrame({"time_steps": np.arange(1, 201), "Y_change": Y_change[:, 0, 1]})
    print(
        p.ggplot(df, p.aes(x="time_steps", y="Y_change"))
        + p.geom_line(color="red")
        + p.labs(title="", x="Time Steps", y="Y Change")
        + p.theme_bw()  
    )


    ### new model 
    parameters_sim = {
        "p_0"    : [0.99, 0.01, 0.0],
        "q"     : [0.0, 0.1, 0.0],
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
    new_model = SIR(parameters_guidance=parameters_sim, N=10000, change_param_values = test_params_keys)
    # new_model.known_params_init()
    new_model.params
    cpts = tf.convert_to_tensor(np.array([[30, 100]]), dtype = tf.int32)

    my_pal = PAL()
    my_pal.evaluate(new_model, Y_change, cpts)

    my_loss = my_pal.optimise_params(new_model, Y_change, cpts, optimizer = tf.keras.optimizers.Adam(learning_rate=0.1), n_grad_steps=2000)
    print(my_loss)

    plt.plot(my_loss)
    plt.show()

    plt.plot(tf.stack(my_loss[-200:], axis = 0))
    plt.show()

    print("Real:", changing_params_sim["gamma"])
    print(tf.exp(new_model.params['gamma']))
    print("Real:", changing_params_sim["beta"])
    print(tf.exp(new_model.params['beta']))



    ####################################
    ### MODEL MISSPECIFICATION ERROR ###
    ####################################

    ### new model 
    parameters_sim = {
        "p_0"    : [0.99, 0.01, 0.0],
        "q"     : [0.0, 0.1, 0.0],
        "gamma" : .4,  # gamma is given
        "beta"  : True   # beta are changing, so both True
    }

    # this bit is just for the changing parameters that do not need to be estimated
    # since they're given for the simulation
    test_params_keys = {
        "beta" :[.2, .5, .05]     # SHIT PARAMETERS TO GET A BAD FIT
    }

    # creating a new model for the simulation
    new_model = SIR(parameters_guidance=parameters_sim, N=10000, change_param_values = test_params_keys)
    # new_model.known_params_init()
    new_model.params
    cpts = tf.convert_to_tensor(np.array([[30, 100]]), dtype = tf.int32)

    my_pal = PAL()
    my_pal.evaluate(new_model, Y_change, cpts)

    my_loss = my_pal.optimise_params(new_model, Y_change, cpts, optimizer = tf.keras.optimizers.Adam(learning_rate=0.1), n_grad_steps=2000)
    print(my_loss)

    plt.plot(my_loss)
    plt.show()

    plt.plot(tf.stack(my_loss[-200:], axis = 0))
    plt.show()

    print("Real:", changing_params_sim["gamma"])
    print(tf.exp(new_model.params['gamma']))
    print("Real:", changing_params_sim["beta"])
    print(tf.exp(new_model.params['beta']))


    ########################################
    #### testing for an extra dimention ####
    ########################################
    ### new model 
    parameters_sim = {
        "p_0"    : [[0.99, 0.01, 0.0]],
        "q"     : [[0.0, 0.1, 0.0]],
        "gamma" : True,  # both gamma and 
        "beta"  : True   # beta are changing, so both True
    }

    # this bit is just for the changing parameters that do not need to be estimated
    # since they're given for the simulation
    test_params_keys = {
        "gamma" :[[.3, 0.5, .05]],  # SHIT PARAMETERS TO GET A BAD FIT
        "beta" :[[.2, .5, .05]]     # SHIT PARAMETERS TO GET A BAD FIT
    }

    # creating a new model for the simulation
    new_model = SIR(parameters_guidance=parameters_sim, N=10000, change_param_values = test_params_keys)
    # new_model.known_params_init()
    new_model.params
    cpts = tf.convert_to_tensor(np.array([[30, 100]]), dtype = tf.int32)

    my_pal = PAL()
    my_pal.evaluate(new_model, Y_change, cpts)

    my_loss = my_pal.optimise_params(new_model, Y_change, cpts, optimizer = tf.keras.optimizers.Adam(learning_rate=0.1), n_grad_steps=2000)
    print(my_loss)

    plt.plot(my_loss)
    plt.show()

    plt.plot(tf.stack(my_loss[-200:], axis = 0))
    plt.show()

    print("Real:", changing_params_sim["gamma"])
    print(tf.exp(new_model.params['gamma']))
    print("Real:", changing_params_sim["beta"])
    print(tf.exp(new_model.params['beta']))


