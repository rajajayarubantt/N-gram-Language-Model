import random
import math
from minigrad.engine import Value
from minigrad.optimizer_zoo import *
from minigrad.base import Module


class Neuron:
    def __init__(self, nin, activation="tanh"):
        self.activation = activation
        self.w = [Value(random.uniform(-1, 1)) for _ in range(nin)]
        self.b = Value(random.uniform(-1, 1))
        
    def __call__(self, x):
        # w*x + b
        act= sum((wi*xi for wi, xi in zip(self.w, x)), self.b)
        
        if self.activation == 'relu':
            out = act.relu()
        elif self.activation == 'tanh':
            out = act.tanh()
        else:
            out = act

        return out
    
    def parameters(self):
        return self.w + [self.b]

class Layer:
    def __init__(self, nin, nout, activation="tanh"):
        self.activation = activation
        self.neurons = [Neuron(nin, activation) for _ in range(nout)]

    def softmax(self, x):
        
        max_xi = max([xi.data for xi in x])
        _x = [xi-max_xi for xi in x]

        exp_x = [xi.exp() for xi in _x]
        sum_exp_x = sum(exp_x)
        sm = [xi / sum_exp_x for xi in exp_x]

        return sm

    def __call__(self, x):
        outs = [n(x) for n in self.neurons]
        
        if self.activation == 'softmax':
            outs = self.softmax(outs)

        return outs
    
    def parameters(self):
        params = []
        for n in self.neurons:
            params.extend(n.parameters())

        return params

class MLP:
    def __init__(self, nin, nouts):
        size = [nin] + nouts
        
        self.layers = [
            Layer(size[i], size[i + 1], 'relu' if i < len(nouts) - 1 else 'softmax')
            for i in range(len(nouts))
        ]

    def __call__(self, x):
        
        for layer in self.layers:
            x = layer(x)

        return x
    
    def parameters(self):
        params = []

        for layer in self.layers:
            params.extend(layer.parameters())

        return params


