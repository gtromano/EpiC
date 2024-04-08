import tensorflow as tf

# parent model class
class Model():
    def __init__(self) -> None:
        pass


# inherited model childer (SIR)
class SIR(Model):
    def __init__(self, parameter_guidance, N) -> None:
        self.parameters_guidance = parameter_guidance
        self.parameters  = self.init_parameter()
        self.N = N

    
    def init_parameter(parameter_guidance):
        # just as an idea
        for p, guidance in zip(self.parameters, self.guidance):
            if guidance:
                p = # here is the parameter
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
        x_0 = self.SIR_step_0(self.N, self.parameters["p_0"])
        y_0 = -10*tf.ones(tf.shape(x_0))

        def body(input, t):

            x_tm1, _ = input

            # final alt
            for key in self.changing_par_keys:
                params_t[key] = choose_param(t, cpts, self.parameters[key], T)

            x_t = self.SIR_step_t(params_t, gamma, x_tm1)
            y_t = SIR_observe_t(q, x_t)

            return x_t, y_t

        X, Y = tf.scan(body, tf.range(0, T), initializer = (x_0, y_0))

        return tf.concat((tf.expand_dims(x_0, axis = 0), X), axis = 0), Y