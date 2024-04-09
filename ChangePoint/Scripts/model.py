import tensorflow as tf

# parent model class
class Model():
    def __init__(self) -> None:
        pass


# inherited model childer (SIR)
class SIR(Model):
    def __init__(self, parameters_guidance, N) -> None:
        self.params_guidance = parameters_guidance
        self.change_par_keys = [key for key, guidance in parameters_guidance.items() if guidance is True]  
        self.statio_par_keys = [key for key, guidance in parameters_guidance.items() if guidance is False]
        self.params = {} # in this dictionary we store the model parameters - use keys as above
        self.N = N

    
    def init_parameter():
        # this function should initialize the parameters as tensorflow objects
        pass
        
    def sampling(self):
        # TODO: patrams init, used to be:
        # for any param, param = model.sampling(...)
        #beta = PAL_sampling(2)
        pass


    def accept_change(self):
        # TODO : this function updates the estimated parameters up to the previous iteration
        # in case a change is detected, e.g.
        # beta = tf.concat((beta, beta[-1:]), axis = 0)
        # beta_no_chage = beta
        pass

    def reject_change(self):
        # TODO : this function re-uses the estimated parameters for improving est on 
        # next iter in case a change is NOT detected (to write in full)
        pass

    def simulate(self, cpts, T):
        x_0 = self.SIR_step_0(self.N, self.params["p_0"])
        y_0 = -10*tf.ones(tf.shape(x_0))

        def body(input, t):

            x_tm1, _ = input

            params_t = {}

            # final alt
            for key in self.changing_par_keys:
                params_t[key] = choose_param(t, cpts, self.params[key], T)

            x_t = self.SIR_step_t(params_t, gamma, x_tm1)
            y_t = SIR_observe_t(q, x_t)

            return x_t, y_t

        X, Y = tf.scan(body, tf.range(0, T), initializer = (x_0, y_0))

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