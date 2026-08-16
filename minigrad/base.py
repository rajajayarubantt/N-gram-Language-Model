class Module:

    def zero_grad(self):
        for p in self.parameters():
            p.grad = 0

    def parameters(self):
        return []

    def softmax(self, x):
            
        max_xi = max([xi.data for xi in x])
        _x = [xi-max_xi for xi in x]

        exp_x = [xi.exp() for xi in _x]
        sum_exp_x = sum(exp_x)
        sm = [xi / sum_exp_x for xi in exp_x]
        return sm

__all__ = ["Module"]