import tensorflow as tf
import tensorflow_probability as tfp
import numpy as np

# parent model class
class Model():
    def __init__(self) -> None:
        pass


# inherited model childer (SIR)
class SIR(Model):

    '''
    params is the dictionary of all the model parameters. 
    Those are accessed through some keys, that will be stored in lists according to the 
    guidance on each parameter. 

    e.g. model.params[YOUR_KEY_HERE]

    Known stationary parameter keys are in known_par_keys
    unknown stationary parameter keys are in statio_par_keys
    unknown changing parameter keys are in change_par_keys

    ** special case ** 
    in case of a simulation, where we have known changing parameter keys, those will 
    be obtained from the function model.simulate() directly, through argument change_param_values

    NOTE: Use python 3.10 as from 3.10 dictionary are ordered and implemented as hash table, so O(1)
    access.
    You can think of a dictionary as an s4 class, or an enviroment in R (hash tables too)


    SIR parameters keys and parameters type:
    "p_0"   : initial distribution, 3 dimentional non-negative numeric summing to 1
    "q"     : emission distribution, 3 dimentional numeric in [0, 1]
    "gamma" : recovery rate, tensor, positive numeric (length depending on no of changepoints + 1)
    "beta"  : transmission rate, tensor, positive numeric (length depending on no of changepoints + 1)

    TODO: write a function that checks all were fed in a way or another

    '''

    def __init__(self, parameters_guidance, N) -> None:
        super().__init__()
        self.params_guidance = parameters_guidance
        self.change_par_keys = [key for key, guidance in parameters_guidance.items() if guidance is True]  
        self.statio_par_keys = [key for key, guidance in parameters_guidance.items() if guidance is False]
        self.known_par_keys =  [key for key, guidance in parameters_guidance.items() if not isinstance(guidance, bool)]
        self.params = {}        # in this dictionary we store the model parameters - use keys as above
        self.N = N # population size
        self.sim_cpts = None # list of confirmed changepoints in the model (e.g. for simulation)
        self.__init_parameters()

 
    def __known_params_init(self):
        for key in self.known_par_keys:
            self.params[key] = tf.convert_to_tensor([self.params_guidance[key]], dtype = tf.float32)
    
    def __statio_params_init(self):
        pass

    def __change_params_init(self):
        pass

    def __init_parameters(self):
        # initializing known parameters
        self.__known_params_init()
        # initializing unkown parameters
        # TODO: to write

    ## IMPORTANT: I am definitiong internal methods with two underscores
    # those are the ones that the user should not see

    def __sampling(self):
        # TODO: patrams init, used to be:
        # for any param, param = model.sampling(...)
        #beta = PAL_sampling(2)
        pass


    def __accept_change(self):
        # TODO : this function updates the estimated parameters up to the previous iteration
        # in case a change is detected, e.g.
        # beta = tf.concat((beta, beta[-1:]), axis = 0)
        # beta_no_chage = beta
        pass

    def __reject_change(self):
        # TODO : this function re-uses the estimated parameters for improving est on 
        # next iter in case a change is NOT detected (to write in full)
        pass

    def __choose_param(self, t, cpts, change_param, T):

        cpts_0T = tf.concat((tf.zeros((tf.shape(cpts)[0], 1), dtype = tf.int32), cpts, T*tf.ones((tf.shape(cpts)[0], 1), dtype = tf.int32)), axis =-1)

        mask = tf.logical_and(cpts_0T[:,:-1]<=t, t<cpts_0T[:,1:])

        return tf.reduce_sum(change_param*tf.cast(mask, dtype = tf.float32), axis =1)

    def make_K(self, x, t, T, cpts):
        
        N = tf.reduce_sum(x, axis = -1)

        if self.params_guidance["beta"] is True:
            # TODO: figure out WHY THE FUCK we need the capital T 
            beta_t = self.__choose_param(t, cpts, self.params['beta'], T)
            prob_SI = 1 - tf.math.exp(-tf.einsum("p,p->p", beta_t, x[...,1]/N))
        else:
            prob_SI = 1 - tf.math.exp(-tf.einsum("p,p->p", self.params['beta'], tf.ones(tf.shape(x[...,1]))))

        if self.params_guidance["gamma"] is True:
            gamma_t = self.__choose_param(t, cpts, self.params['gamma'], T)
            prob_IR = 1 - tf.math.exp(-tf.einsum("p,p->p", gamma_t, x[...,1]/N))
        else:
            prob_IR = 1 - tf.math.exp(-tf.einsum("p,p->p", self.params['gamma'], tf.ones(tf.shape(x[...,1]))))


        prob_SI = tf.expand_dims(prob_SI, axis = -1)
        prob_IR = tf.expand_dims(prob_IR, axis = -1)

        K_x_row_1 = tf.concat((             1 -  prob_SI  ,                   prob_SI  , tf.zeros(tf.shape(prob_SI)) ), axis = -1)
        K_x_row_2 = tf.concat((tf.zeros(tf.shape(prob_SI)),               1 - prob_IR  ,                   prob_IR   ), axis = -1)
        K_x_row_3 = tf.concat((tf.zeros(tf.shape(prob_SI)), tf.zeros(tf.shape(prob_SI)),  tf.ones(tf.shape(prob_SI)) ), axis = -1)

        return tf.stack((K_x_row_1, K_x_row_2, K_x_row_3), axis = -2)
    
    # initial step of the SIR model
    def __SIR_step_0(self):
        X_0 = tfp.distributions.Multinomial(total_count = self.N, probs = self.params["p_0"])
        return X_0.sample()
    
    def __SIR_step_t(self, x_tm1, t, T):
        
        K_tm1 = self.make_K(x_tm1, t, T, self.sim_cpts)

        multinomial_kernel = tfp.distributions.Multinomial(x_tm1, probs = K_tm1)

        Z_tm1_t = multinomial_kernel.sample()

        return tf.reduce_sum(Z_tm1_t, axis = -2)

    def __SIR_observe_t(self, x_t):

        if self.params_guidance["q"] is True:
            # TODO ##gamma_t = self.__choose_param(t, self.sim_cpts, self.params['gamma'], T)
            # LORENZO FIXA QUESTA ROBA - LORENZO FIXA QUESTA ROBA - LORENZO FIXA QUESTA ROBA - LORENZO FIXA QUESTA ROBA - LORENZO FIXA QUESTA ROBA - LORENZO FIXA QUESTA ROBA - LORENZO FIXA QUESTA ROBA - LORENZO FIXA QUESTA ROBA
            # prob_IR = 1 - tf.math.exp(-tf.einsum("p,p->p", gamma_t, x[...,1]/N))
            pass
        else:
            q_expanded = tf.einsum("pi,pi->pi", tf.ones(tf.shape(x_t)), self.params["q"])

        emission_distribution = tfp.distributions.Binomial(x_t, probs = q_expanded)

        return emission_distribution.sample()

    # TODO: to remove after development AND INFORM USER
    # @tf.function(jit_compile=True, reduce_retracing=True)
    def simulate(self, change_param_values, cpts, T):

        # initializing the known parameters
        # self.__known_params_init()
        
        # initializing the changing parameters values 
        for key in self.change_par_keys:
            self.params[key] = tf.convert_to_tensor([change_param_values[key]], dtype = tf.float32)
        
        # initializing the simulation changepoint list
        self.sim_cpts = tf.convert_to_tensor(np.array([cpts]), dtype = tf.int32)

        x_0 = self.__SIR_step_0()
        y_0 = -10*tf.ones(tf.shape(x_0))

        def body(input, t):

            x_tm1, _ = input
        
            # TODO: change this code to reflect multiple changing parameters
            x_t = self.__SIR_step_t(x_tm1, t, T)
            y_t = self.__SIR_observe_t(x_t)

            return x_t, y_t

        X, Y = tf.scan(body, tf.range(0, T), initializer = (x_0, y_0))

        # TODO: Question, should we be 
        # re-initializing the parameters to zero at the end of the simulations
        # THIS IS TO AVOID CONTAMINATIONS 
        # self.params = {}

        return tf.concat((tf.expand_dims(x_0, axis = 0), X), axis = 0), Y









     
if __name__ == "__main__":
    parameters_test = {
        "p1" : True,    # changes and is estimated
        "p2" : True,    # changes and is estimated
        "p3" : 456,     # is known and given
        "p4" : False,   # stationary and is estimated
        "p5" : True,    # changes and is estimated
        "p6" : False    # stationary and is estimated
     }
    test = SIR(parameters_test, 12345)
    # these keys will be used to access the dictionary of parameters "params"
    # TO WRITE but see an example in simulate on how to create and access this 
    # parameter dictionary
    print(test.change_par_keys)
    print(test.statio_par_keys)
    print(test.known_par_keys)

    ### OLD SIMULATION ###

    # ### trying to recreate the simulation with just the changing beta
    # parameters_sim = {
    #     "p_0"    : [0.99, 0.01, 0.0],
    #     "q"     : [0.0, 0.1, 0.0],
    #     "gamma" : 0.1,
    #     "beta"  : True
    # }

    # # creating a new model for the simulation
    # sim_model = SIR(parameters_sim, N=10000)

    # # this bit is just for the changing parameters that do not need to be estimated
    # # since they're given for the simulation
    # changing_params_sim = {
    #     "beta" :[.2, .05, .5]
    # }

    # X_change, Y_change = sim_model.simulate(change_param_values=changing_params_sim, cpts=[30, 100], T = 200)

    # import pandas as pd
    # import plotnine as p

    # df = pd.DataFrame({"time_steps": np.arange(1, 201), "Y_change": Y_change[:, 0, 1]})
    # print(
    #     p.ggplot(df, p.aes(x="time_steps", y="Y_change"))
    #     + p.geom_line(color="red")
    #     + p.labs(title="", x="Time Steps", y="Y Change")
    #     + p.theme_bw()  
    # )

    # ### NEW SIMULATION ###
    # # just change in gamma
    
    # ### trying to recreate the simulation with just the changing beta
    # parameters_sim = {
    #     "p_0"    : [0.99, 0.01, 0.0],
    #     "q"     : [0.0, 0.1, 0.0],
    #     "gamma" : True,
    #     "beta"  : 0.1
    # }

    # # creating a new model for the simulation
    # sim_model = SIR(parameters_sim, N=10000)

    # # this bit is just for the changing parameters that do not need to be estimated
    # # since they're given for the simulation
    # changing_params_sim = {
    #     "gamma" :[.3, 0.05, .5]
    # }

    # X_change, Y_change = sim_model.simulate(change_param_values=changing_params_sim, cpts=[30, 100], T = 200)

    # import pandas as pd
    # import plotnine as p

    # df = pd.DataFrame({"time_steps": np.arange(1, 201), "Y_change": Y_change[:, 0, 1]})
    # print(
    #     p.ggplot(df, p.aes(x="time_steps", y="Y_change"))
    #     + p.geom_line(color="red")
    #     + p.labs(title="", x="Time Steps", y="Y Change")
    #     + p.theme_bw()  
    # )

    ### CHANGE IN BOTH GAMMA AND BETA ###

    ### trying to recreate the simulation with just the changing beta
    parameters_sim = {
        "p_0"    : [0.99, 0.01, 0.0],
        "q"     : [0.0, 0.1, 0.0],
        "gamma" : True,  # both gamma and 
        "beta"  : True   # beta are changing, so both True
    }

    # creating a new model for the simulation
    sim_model = SIR(parameters_sim, N=10000)

    # this bit is just for the changing parameters that do not need to be estimated
    # since they're given for the simulation
    changing_params_sim = {
        "gamma" :[.3, 0.05, .5],
        "beta" :[.2, .05, .5]
    }

    X_change, Y_change = sim_model.simulate(change_param_values=changing_params_sim, cpts=[30, 100], T = 200)

    import pandas as pd
    import plotnine as p

    df = pd.DataFrame({"time_steps": np.arange(1, 201), "Y_change": Y_change[:, 0, 1]})
    print(
        p.ggplot(df, p.aes(x="time_steps", y="Y_change"))
        + p.geom_line(color="red")
        + p.labs(title="", x="Time Steps", y="Y Change")
        + p.theme_bw()  
    )
