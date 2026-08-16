import math
from minigrad.base import Module

class SGD(Module):
    def __init__(self, parameters, lr=0.001):
        self.parameters = parameters
        self.lr = lr


    def step(self):

        for p in self.parameters:

            p.data -= self.lr * p.grad


    def zero_grad(self):
        for p in self.parameters:
            p.grad = 0.0

class SGD_Momemtum(Module):
    def __init__(self, parameters, lr=0.001, momentum=0.9):
        self.parameters = parameters
        self.lr = lr
        self.momentum = momentum

        self.velocity = {
            id(p): 0.0
            for p in parameters
        }
        self.velocity_history = []

    def step(self):

        velocity_squared = 0.0
        for p in self.parameters:
            v = self.velocity[id(p)]

            v = self.momentum * v + p.grad

            self.velocity[id(p)] = v

            p.data -= self.lr * v

            velocity_squared += v * v
        
        velocity_norm = math.sqrt(velocity_squared)
        self.velocity_history.append(velocity_norm)

    def zero_grad(self):
        for p in self.parameters:
            p.grad = 0.0

class RMSprop(Module):

    def __init__(self, parameters, lr=0.001, beta=0.9, eps=1e-8):
        self.parameters = parameters
        self.lr = lr
        self.beta = beta
        self.eps = eps

        self.square_avg = {
            id(p): 0.0
            for p in parameters
        }

    def step(self):

        for p in self.parameters:
            # Step 1 — Update squared-gradient average
            
            grad = p.grad
            self.square_avg[id(p)] = (self.beta * self.square_avg[id(p)]) + (1- self.beta) * (grad**2)

            # Step 2 — Update parameter
            p.data -= self.lr * grad/(math.sqrt(self.square_avg[id(p)]) + self.eps)

    def zero_grad(self):

        for p in self.parameters:
            p.grad = 0.0


class Adam(Module):
    def __init__(self, parameters, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        self.parameters = parameters
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps

        self.avg = {
            id(p): 0.0
            for p in parameters
        }

        self.square_avg = {
            id(p): 0.0
            for p in parameters
        }

        self.t = 0

    def step(self):

        self.t += 1

        for p in self.parameters:

            g = p.grad
        
            # Average of gradients
            # What direction has the gradient been moving?
            self.avg[id(p)] = self.beta1 * self.avg[id(p)] + (1-self.beta1) * g

            # Average of squared gradients:
            # How large have the gradients been?
            self.square_avg[id(p)] = self.beta2 *self.square_avg[id(p)] + (1-self.beta2) * g**2

            # Bias correction
            m_hat = self.avg[id(p)] / (1 - self.beta1 ** self.t) 
            v_hat = self.square_avg[id(p)] / (1 - self.beta2 ** self.t)
        
            # Update
            p.data -= self.lr * m_hat / (math.sqrt(v_hat) + self.eps)

    def zero_grad(self):
    
        for p in self.parameters:
            p.grad = 0.0


class AdamW(Module):
    def __init__(self, parameters, lr=0.001,  beta1=0.9, beta2=0.999, eps=1e-8, weight_decay= 0.01,):
        self.parameters = parameters
        self.lr = lr
        self.weight_decay = weight_decay
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps

        self.avg = {
            id(p): 0.0
            for p in parameters
        }

        self.square_avg = {
            id(p): 0.0
            for p in parameters
        }

        self.t = 0


    def step(self):

        self.t += 1

        for p in self.parameters:

            g = p.grad
        
            # Average of gradients
            # What direction has the gradient been moving?
            self.avg[id(p)] = self.beta1 * self.avg[id(p)] + (1-self.beta1) * g

            # Average of squared gradients:
            # How large have the gradients been?
            self.square_avg[id(p)] = self.beta2 *self.square_avg[id(p)] + (1-self.beta2) * g**2

            # Bias correction
            m_hat = self.avg[id(p)] / (1 - self.beta1 ** self.t) 
            v_hat = self.square_avg[id(p)] / (1 - self.beta2 ** self.t)

            # Adam update
            ad = self.lr * m_hat / (math.sqrt(v_hat) + self.eps)

            wd = self.lr * self.weight_decay * p.data
            
            # Update
            p.data -= ad 
            p.data -= wd

    def zero_grad(self):
    
        for p in self.parameters:
            p.grad = 0.0


__all__ = ["SGD", "SGD_Momemtum", "RMSprop", "Adam", "AdamW"]
