from utils import *

# TODO we want to handle all the parameters separately, so the q will be decompose in 3 scalars and same story for the p_0, but with 2 scalars
# This decomposition should work
# p_0^R = p_0^R
# (1 - p_0^R)p_0^I = p_0^I
# (1 - p_0^R)(1-p_0^I) = p_0^S

# TODO We need to rewrite the likelihood_computation test for q and p_0 and do it for the scenarios that are weird in the simulation study

# TODO Maybe new code design if we bother
# How to handle prevalence and incidence might require some redesigning
# Might need to hae a make_p_0 and a make_q

# TODO  the user should have the option to choose the starting values, maybe some sensible default choices are:
# p_0^R = 0
# p_0^I = 0.05
# q_S, q_I, q_R = 0.1
# beta = 0.1
# gamma = 0.1
# Might need a simulation study with random initialization that show that everything stay the same


# parent model class
class Model():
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
    '''

    def __init__(self, parameters_guidance, N, change_param_values = None) -> None:
        self.change_param_values = change_param_values
        self.params_guidance = parameters_guidance
        self.change_par_keys = [key for key, guidance in parameters_guidance.items() if guidance is True]  
        self.statio_par_keys = [key for key, guidance in parameters_guidance.items() if guidance is False]
        self.known_par_keys =  [key for key, guidance in parameters_guidance.items() if not isinstance(guidance, bool)]
        self.params = {}        # in this dictionary we store the model parameters - use keys as above
        self.N = N # population size


    def choose_param(self, t, cpts, change_param, T):

        cpts_0T = tf.concat((tf.zeros((tf.shape(cpts)[0], 1), dtype = tf.int32), cpts, T*tf.ones((tf.shape(cpts)[0], 1), dtype = tf.int32)), axis =-1)

        mask = tf.logical_and(cpts_0T[:,:-1]<=t, t<cpts_0T[:,1:])

        return tf.reduce_sum(change_param*tf.cast(mask, dtype = tf.float32), axis =1)
    
    # TODO the concat should be done here maybe, as we are preparing for the next change in this moment
    def init_parallel_parameters(self, length_window):

        for key in self.params:
            if tf.shape(tf.shape(self.params[key]))==1: #(key == "beta" or key == "gamma") and (key not in self.change_par_keys):
                self.params[key] = self.params[key]*tf.ones((length_window))
            else:
                self.params[key] = tf.repeat(self.params[key], repeats = length_window, axis = 0) # self.params[key]*tf.ones((length_window, 1))    

    def accept_change(self, index_hat):
        # this function updates the estimated parameters up to the previous iteration
        # in case a change is detected, e.g.
        for key in self.change_par_keys:
            param_hat = self.params[key][index_hat:(index_hat+1), :]
            self.params[key] = tf.concat((param_hat, param_hat[:, -1:]), axis = 1)
        
        for key in self.statio_par_keys + self.known_par_keys:
            self.params[key] = self.params[key][index_hat:(index_hat+1),...] # A[1:2,...] = A[1:2]

    def reject_change(self, index_hat):
        for key in self.params:
            self.params[key] = self.params[key][index_hat:(index_hat+1),...]
    
    def final_estimation(self, index_hat):
        for key in self.change_par_keys:
            self.params[key] = self.params[key][index_hat, :-1]
        
        for key in self.statio_par_keys + self.known_par_keys:
            self.params[key] = self.params[key][index_hat,...] # A[1:2,...] = A[1:2]

# TODO probably have a class prevalence model and incidence model and the the different SIR, SEIR etc...

# inherited model childer (SIR)
class SIR(Model):

    '''
    SIR parameters keys and parameters type:
    "p_0"   : initial distribution, 3 dimentional non-negative numeric summing to 1
    "q"     : emission distribution, 3 dimentional numeric in [0, 1]
    "gamma" : recovery rate, tensor, positive numeric (length depending on no of changepoints + 1)
    "beta"  : transmission rate, tensor, positive numeric (length depending on no of changepoints + 1)

    TODO: write a function that checks all were fed in a way or another

    '''

    def __init__(self, parameters_guidance, N, change_param_values) -> None:
        super().__init__(parameters_guidance, N, change_param_values)
        self.__known_params_init()
        if change_param_values is not None:
            # here we are in the simulation case
            self.__sim_parameter_init()
        else:
            # here we are in the estimation case
            self.__init_unknown_parameters()


    def __known_params_init(self):
        for key in self.known_par_keys:
            if key == "beta" or key == "gamma":
                # TODO: add a check that the parameter guidance is of length 1
                self.params[key] = tf.math.log(tf.convert_to_tensor([self.params_guidance[key]], dtype = tf.float32))
            elif key == "q":
                self.params[key] = logit(tf.convert_to_tensor([self.params_guidance[key]], dtype = tf.float32))
            elif key == "p_0":
                if np.sum(self.params_guidance[key]) != 1:
                    raise KeyError("'p' vector needs to sum to 1")
                self.params[key] = logit(tf.convert_to_tensor([self.params_guidance[key]], dtype = tf.float32))
            else:
                raise KeyError("Only 'beta', 'gamma', 'q', 'p_0' parameters are allowed in SIR.")

    def __sim_parameter_init(self):
        # sampling the changing parameters
        for key in self.change_par_keys:
            if key == "beta" or key == "gamma":
                self.params[key] = tf.math.log(tf.convert_to_tensor([self.change_param_values[key]], dtype = tf.float32))
            else:
                raise KeyError("Only 'beta' and 'gamma' parameters are allowed to change in SIR.")

 
    def __init_unknown_parameters(self):
        # sampling the changing parameters
        for key in self.change_par_keys:
            if key == "beta" or key == "gamma":
                # sample is drawn from a normal since it's on an unconstrained (log) scale
                # 2 is for the pre-change and post-change param
                self.params[key] = tfp.distributions.Normal(loc = -1.0, scale = 0.25).sample((1, 2))
            else:
                raise KeyError("Only 'beta' and 'gamma' parameters are allowed to change in SIR.")
        
        # sampling the stationary parameters
        for key in self.statio_par_keys:
            if key == "beta" or key == "gamma":
                # sample is drawn from a normal since it's on an unconstrained (log) scale
                self.params[key] = tfp.distributions.Normal(loc = 0.0, scale = 1.0).sample((1))
            elif key == "q":
                self.params[key] = tfp.distributions.Normal(loc = 0.0, scale = 1.0).sample((1, 3))
            elif key == "p_0":
                # initializing giving more weight to the initial distibution
                self.params[key] =  logit(tf.convert_to_tensor([[98/100, 1/100, 1/100]], dtype = tf.float32))
            else:
                raise KeyError("Only 'beta', 'gamma', 'q', 'p_0' parameters are allowed in SIR.")

    def export_final_parameters(self):
        out_dict = {}
        for key, value in self.params.items():
            if key == "beta" or key == "gamma":
                out_dict[key] = tf.exp(value).numpy()
            else:
                out_dict[key] = tf.math.sigmoid(value).numpy()
        return(out_dict)


    def make_K(self, x, t, T, cpts):
        
        # x is the expected state
        
        norm_N = tf.reduce_sum(x, axis = -1)

        if self.params_guidance["beta"] is True:
            beta_t = self.choose_param(t, cpts, tf.math.exp(self.params['beta']), T)
            prob_SI = 1 - tf.math.exp(-tf.einsum("p,p->p", beta_t, x[...,1]/norm_N))
        else:
            prob_SI = 1 - tf.math.exp(-tf.einsum("p,p->p", tf.math.exp(self.params['beta']), x[...,1]/norm_N))

        if self.params_guidance["gamma"] is True:
            gamma_t = self.choose_param(t, cpts, tf.math.exp(self.params['gamma']), T)
            prob_IR = 1 - tf.math.exp(-tf.einsum("p,p->p", gamma_t, tf.ones(tf.shape(x[...,1]))))
        else:
            prob_IR = 1 - tf.math.exp(-tf.einsum("p,p->p", tf.math.exp(self.params['gamma']), tf.ones(tf.shape(x[...,1]))))


        prob_SI = tf.expand_dims(prob_SI, axis = -1)
        prob_IR = tf.expand_dims(prob_IR, axis = -1)

        K_x_row_1 = tf.concat((             1 -  prob_SI  ,                   prob_SI  , tf.zeros(tf.shape(prob_SI)) ), axis = -1)
        K_x_row_2 = tf.concat((tf.zeros(tf.shape(prob_SI)),               1 - prob_IR  ,                   prob_IR   ), axis = -1)
        K_x_row_3 = tf.concat((tf.zeros(tf.shape(prob_SI)), tf.zeros(tf.shape(prob_SI)),  tf.ones(tf.shape(prob_SI)) ), axis = -1)

        return tf.stack((K_x_row_1, K_x_row_2, K_x_row_3), axis = -2)
    
    # initial step of the SIR model
    def step_0(self):
        X_0 = tfp.distributions.Multinomial(total_count = self.N, probs = tf.math.sigmoid(self.params["p_0"]))
        return X_0.sample()
    
    def step_t(self, x_tm1, t, T, cpts):
        
        K_tm1 = self.make_K(x_tm1, t, T, cpts)

        multinomial_kernel = tfp.distributions.Multinomial(x_tm1, probs = K_tm1)

        Z_tm1_t = multinomial_kernel.sample()

        return tf.reduce_sum(Z_tm1_t, axis = -2)

    def observe_t(self, x_t):
	# q_vec = tf.concat((self.params["q_1"]))
        q_expanded = tf.einsum("pi,pi->pi", tf.ones(tf.shape(x_t)), tf.math.sigmoid(self.params["q"]))

        emission_distribution = tfp.distributions.Binomial(x_t, probs = q_expanded)

        return emission_distribution.sample()
    
# inherited model childer (SIR)
class SIR_incidence(Model):

    '''
    SIR parameters keys and parameters type:
    "p_0"   : initial distribution, 3 dimentional non-negative numeric summing to 1
    "q"     : emission distribution, 3 dimentional numeric in [0, 1]
    "gamma" : recovery rate, tensor, positive numeric (length depending on no of changepoints + 1)
    "beta"  : transmission rate, tensor, positive numeric (length depending on no of changepoints + 1)

    TODO: write a function that checks all were fed in a way or another

    '''

    def __init__(self, parameters_guidance, N, change_param_values) -> None:
        super().__init__(parameters_guidance, N, change_param_values)
        self.__known_params_init()
        if change_param_values is not None:
            # here we are in the simulation case
            self.__sim_parameter_init()
        else:
            # here we are in the estimation case
            self.__init_unknown_parameters()


    def __known_params_init(self):
        for key in self.known_par_keys:
            if key == "beta" or key == "gamma":
                # TODO: add a check that the parameter guidance is of length 1
                self.params[key] = tf.math.log(tf.convert_to_tensor([self.params_guidance[key]], dtype = tf.float32))
            elif key == "q":
                self.params[key] = logit(tf.convert_to_tensor([self.params_guidance[key]], dtype = tf.float32))
            elif key == "p_0":
                if np.sum(self.params_guidance[key]) != 1:
                    raise KeyError("'p' vector needs to sum to 1")
                self.params[key] = logit(tf.convert_to_tensor([self.params_guidance[key]], dtype = tf.float32))
            else:
                raise KeyError("Only 'beta', 'gamma', 'q', 'p_0' parameters are allowed in SIR.")

    def __sim_parameter_init(self):
        # sampling the changing parameters
        for key in self.change_par_keys:
            if key == "beta" or key == "gamma":
                self.params[key] = tf.math.log(tf.convert_to_tensor([self.change_param_values[key]], dtype = tf.float32))
            else:
                raise KeyError("Only 'beta' and 'gamma' parameters are allowed to change in SIR.")

 
    def __init_unknown_parameters(self):
        # sampling the changing parameters
        for key in self.change_par_keys:
            if key == "beta" or key == "gamma":
                # sample is drawn from a normal since it's on an unconstrained (log) scale
                # 2 is for the pre-change and post-change param
                self.params[key] = tfp.distributions.Normal(loc = 0.0, scale = 1.0).sample((1, 2))
            else:
                raise KeyError("Only 'beta' and 'gamma' parameters are allowed to change in SIR.")
        
        # sampling the stationary parameters
        for key in self.statio_par_keys:
            if key == "beta" or key == "gamma":
                # sample is drawn from a normal since it's on an unconstrained (log) scale
                self.params[key] = tfp.distributions.Normal(loc = 0.0, scale = 1.0).sample((1))
            elif key == "q":
                self.params[key] = tfp.distributions.Normal(loc = 0.0, scale = 1.0).sample((1, 3, 3))
            elif key == "p_0":
                # initializing giving more weight to the initial distibution
                self.params[key] =  logit(tf.convert_to_tensor([[98/100, 1/100, 1/100]], dtype = tf.float32))
            else:
                raise KeyError("Only 'beta', 'gamma', 'q', 'p_0' parameters are allowed in SIR.")

    def export_final_parameters(self):
        out_dict = {}
        for key, value in self.params.items():
            if key == "beta" or key == "gamma":
                out_dict[key] = tf.exp(value).numpy()
            else:
                out_dict[key] = tf.math.sigmoid(value).numpy()
        return(out_dict)


    def make_K(self, Z, t, T, cpts):
        
        # x is the expected state
        x = tf.reduce_sum(Z, axis = -2)
        
        norm_N = tf.reduce_sum(x, axis = -1)

        if self.params_guidance["beta"] is True:
            beta_t = self.choose_param(t, cpts, tf.math.exp(self.params['beta']), T)
            prob_SI = 1 - tf.math.exp(-tf.einsum("p,p->p", beta_t, x[...,1]/norm_N))
        else:
            prob_SI = 1 - tf.math.exp(-tf.einsum("p,p->p", tf.math.exp(self.params['beta']), x[...,1]/norm_N))

        if self.params_guidance["gamma"] is True:
            gamma_t = self.choose_param(t, cpts, tf.math.exp(self.params['gamma']), T)
            prob_IR = 1 - tf.math.exp(-tf.einsum("p,p->p", gamma_t, tf.ones(tf.shape(x[...,1]))))
        else:
            prob_IR = 1 - tf.math.exp(-tf.einsum("p,p->p", tf.math.exp(self.params['gamma']), tf.ones(tf.shape(x[...,1]))))


        prob_SI = tf.expand_dims(prob_SI, axis = -1)
        prob_IR = tf.expand_dims(prob_IR, axis = -1)

        K_x_row_1 = tf.concat((             1 -  prob_SI  ,                   prob_SI  , tf.zeros(tf.shape(prob_SI)) ), axis = -1)
        K_x_row_2 = tf.concat((tf.zeros(tf.shape(prob_SI)),               1 - prob_IR  ,                   prob_IR   ), axis = -1)
        K_x_row_3 = tf.concat((tf.zeros(tf.shape(prob_SI)), tf.zeros(tf.shape(prob_SI)),  tf.ones(tf.shape(prob_SI)) ), axis = -1)

        return tf.stack((K_x_row_1, K_x_row_2, K_x_row_3), axis = -2)
    
    # initial step of the SIR model
    def step_0(self):
        X_0 = tfp.distributions.Multinomial(total_count = self.N, probs = tf.math.sigmoid(self.params["p_0"]))
        return tf.linalg.diag(X_0.sample())
    
    def step_t(self, Z_tm2_tm1, t, T, cpts):
        
        K_tm1 = self.make_K(Z_tm2_tm1, t, T, cpts)
        x_tm1 = tf.reduce_sum(Z_tm2_tm1, axis = -2)

        multinomial_kernel = tfp.distributions.Multinomial(x_tm1, probs = K_tm1)

        Z_tm1_t = multinomial_kernel.sample()

        return Z_tm1_t

    def observe_t(self, Z_tm1_t):
        q_expanded = tf.einsum("pij,pij->pij", tf.ones(tf.shape(Z_tm1_t)), tf.math.sigmoid(self.params["q"]))

        emission_distribution = tfp.distributions.Binomial(Z_tm1_t, probs = q_expanded)

        return emission_distribution.sample()
    
  
# inherited model childer (SIR)
class SEIR_incidence(Model):

    #TODO change doc
    '''
    SIR parameters keys and parameters type:
    "p_0"   : initial distribution, 3 dimentional non-negative numeric summing to 1
    "q"     : emission distribution, 3 dimentional numeric in [0, 1]
    "gamma" : recovery rate, tensor, positive numeric (length depending on no of changepoints + 1)
    "beta"  : transmission rate, tensor, positive numeric (length depending on no of changepoints + 1)

    TODO: write a function that checks all were fed in a way or another

    '''

    def __init__(self, parameters_guidance, N, change_param_values) -> None:
        super().__init__(parameters_guidance, N, change_param_values)
        self.__known_params_init()
        if change_param_values is not None:
            # here we are in the simulation case
            self.__sim_parameter_init()
        else:
            # here we are in the estimation case
            self.__init_unknown_parameters()


    def __known_params_init(self):
        for key in self.known_par_keys:
            if key == "beta" or key == "rho" or key == "gamma":
                # TODO: add a check that the parameter guidance is of length 1
                self.params[key] = tf.math.log(tf.convert_to_tensor([self.params_guidance[key]], dtype = tf.float32))
            elif key == "q":
                self.params[key] = logit(tf.convert_to_tensor([self.params_guidance[key]], dtype = tf.float32))
            elif key == "p_0":
                if np.sum(self.params_guidance[key]) != 1:
                    raise KeyError("'p' vector needs to sum to 1")
                self.params[key] = logit(tf.convert_to_tensor([self.params_guidance[key]], dtype = tf.float32))
            else:
                raise KeyError("Only 'beta', 'rho', 'gamma', 'q', 'p_0' parameters are allowed in SIR.")

    def __sim_parameter_init(self):
        # sampling the changing parameters
        for key in self.change_par_keys:
            if key == "beta" or key == "rho" or key == "gamma":
                self.params[key] = tf.math.log(tf.convert_to_tensor([self.change_param_values[key]], dtype = tf.float32))
            else:
                raise KeyError("Only 'beta', 'rho' and 'gamma' parameters are allowed to change in SIR.")

 
    def __init_unknown_parameters(self):
        # sampling the changing parameters
        for key in self.change_par_keys:
            if key == "beta" or key == "gamma" or key == "gamma":
                # sample is drawn from a normal since it's on an unconstrained (log) scale
                # 2 is for the pre-change and post-change param
                self.params[key] = tfp.distributions.Normal(loc = 0.0, scale = 1.0).sample((1, 2))
            else:
                raise KeyError("Only 'beta', 'rho' and 'gamma' parameters are allowed to change in SIR.")
        
        # sampling the stationary parameters
        for key in self.statio_par_keys:
            if key == "beta" or key == "rho" or key == "gamma":
                # sample is drawn from a normal since it's on an unconstrained (log) scale
                self.params[key] = tfp.distributions.Normal(loc = 0.0, scale = 1.0).sample((1))
            elif key == "q":
                self.params[key] = tfp.distributions.Normal(loc = 0.0, scale = 1.0).sample((1, 4, 4))
            elif key == "p_0":
                # initializing giving more weight to the initial distibution
                self.params[key] =  logit(tf.convert_to_tensor([[97/100, 1/100, 1/100, 1/100]], dtype = tf.float32))
            else:
                raise KeyError("Only 'beta', 'gamma', 'rho', 'q', 'p_0' parameters are allowed in SIR.")

    def export_final_parameters(self):
        out_dict = {}
        for key, value in self.params.items():
            if key == "beta" or key == "rho" or key == "gamma":
                out_dict[key] = tf.exp(value).numpy()
            else:
                out_dict[key] = tf.math.sigmoid(value).numpy()
        return(out_dict)

    def make_K(self, Z, t, T, cpts):
        
        # x is the expected state
        x = tf.reduce_sum(Z, axis = -2)
        
        norm_N = tf.reduce_sum(x, axis = -1)

        if self.params_guidance["beta"] is True:
            beta_t = self.choose_param(t, cpts, tf.math.exp(self.params['beta']), T)
            prob_SE = 1 - tf.math.exp(-tf.einsum("p,p->p", beta_t, x[...,2]/norm_N))
        else:
            prob_SE = 1 - tf.math.exp(-tf.einsum("p,p->p", tf.math.exp(self.params['beta']), x[...,2]/norm_N))

        if self.params_guidance["rho"] is True:
            gamma_t = self.choose_param(t, cpts, tf.math.exp(self.params['rho']), T)
            prob_EI = 1 - tf.math.exp(-tf.einsum("p,p->p", gamma_t, tf.ones(tf.shape(x[...,1]))))
        else:
            prob_EI = 1 - tf.math.exp(-tf.einsum("p,p->p", tf.math.exp(self.params['rho']), tf.ones(tf.shape(x[...,2]))))
            
        if self.params_guidance["gamma"] is True:
            gamma_t = self.choose_param(t, cpts, tf.math.exp(self.params['gamma']), T)
            prob_IR = 1 - tf.math.exp(-tf.einsum("p,p->p", gamma_t, tf.ones(tf.shape(x[...,1]))))
        else:
            prob_IR = 1 - tf.math.exp(-tf.einsum("p,p->p", tf.math.exp(self.params['gamma']), tf.ones(tf.shape(x[...,2]))))


        prob_SE = tf.expand_dims(prob_SE, axis = -1)
        prob_EI = tf.expand_dims(prob_EI, axis = -1)
        prob_IR = tf.expand_dims(prob_IR, axis = -1)

        K_x_row_1 = tf.concat((             1 -  prob_SE  ,                   prob_SE  , tf.zeros(tf.shape(prob_SE)), tf.zeros(tf.shape(prob_SE)) ), axis = -1)
        K_x_row_2 = tf.concat((tf.zeros(tf.shape(prob_SE)),               1 - prob_EI  ,                   prob_EI  , tf.zeros(tf.shape(prob_SE)) ), axis = -1)
        K_x_row_3 = tf.concat((tf.zeros(tf.shape(prob_SE)), tf.zeros(tf.shape(prob_SE)),               1 - prob_IR  ,                   prob_IR   ), axis = -1)
        K_x_row_4 = tf.concat((tf.zeros(tf.shape(prob_SE)), tf.zeros(tf.shape(prob_SE)), tf.zeros(tf.shape(prob_SE)),  tf.ones(tf.shape(prob_SE)) ), axis = -1)

        return tf.stack((K_x_row_1, K_x_row_2, K_x_row_3, K_x_row_4), axis = -2)
    
    # initial step of the SIR model
    def step_0(self):
        X_0 = tfp.distributions.Multinomial(total_count = self.N, probs = tf.math.sigmoid(self.params["p_0"]))
        return tf.linalg.diag(X_0.sample())
    
    def step_t(self, Z_tm2_tm1, t, T, cpts):
        
        K_tm1 = self.make_K(Z_tm2_tm1, t, T, cpts)
        x_tm1 = tf.reduce_sum(Z_tm2_tm1, axis = -2)

        multinomial_kernel = tfp.distributions.Multinomial(x_tm1, probs = K_tm1)

        Z_tm1_t = multinomial_kernel.sample()

        return Z_tm1_t

    def observe_t(self, Z_tm1_t):
        q_expanded = tf.einsum("pij,pij->pij", tf.ones(tf.shape(Z_tm1_t)), tf.math.sigmoid(self.params["q"]))

        emission_distribution = tfp.distributions.Binomial(Z_tm1_t, probs = q_expanded)

        return emission_distribution.sample()


     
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

