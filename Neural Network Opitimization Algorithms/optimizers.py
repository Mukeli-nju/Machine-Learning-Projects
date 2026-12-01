# -*- coding: utf-8 -*-
"""从零实现的八种优化算法（完全不依赖 torch.optim，仅用张量运算手写更新公式）。

统一接口：
    opt = SomeOptimizer(model.parameters(), lr=..., ...)
    opt.zero_grad()
    loss.backward()
    opt.step()

为支持 Nesterov 加速梯度（NAG）需要在"前瞻点"求梯度，基类额外提供
pre_gradient() / post_gradient() 两个钩子，默认什么都不做。
"""

import torch


class OptimizerBase(object):
    """所有手写优化器的公共基类。"""

    def __init__(self, params, lr):
        self.params = [p for p in params]
        self.lr = lr

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    def pre_gradient(self):
        """反向传播之前的钩子（NAG 用于把参数推到前瞻点）。"""
        pass

    def post_gradient(self):
        """反向传播之后的钩子（NAG 用于把参数还原）。"""
        pass

    def step(self):
        raise NotImplementedError


class SGD(OptimizerBase):
    """随机梯度下降（每次用一个样本的梯度更新）。"""

    def step(self):
        for p in self.params:
            p.data.add_(p.grad, alpha=-self.lr)


class MiniBatchGD(OptimizerBase):
    """小批量梯度下降（每次用一批样本的平均梯度更新）。"""

    def step(self):
        for p in self.params:
            p.data.add_(p.grad, alpha=-self.lr)


class GD(OptimizerBase):
    """全批量梯度下降（每次用全部训练样本的梯度更新）。"""

    def step(self):
        for p in self.params:
            p.data.add_(p.grad, alpha=-self.lr)


class Momentum(OptimizerBase):
    """动量法：v <- beta*v + g,  theta <- theta - lr*v"""

    def __init__(self, params, lr, beta=0.9):
        super(Momentum, self).__init__(params, lr)
        self.beta = beta
        self.v = [torch.zeros_like(p) for p in self.params]

    def step(self):
        for p, v in zip(self.params, self.v):
            v.mul_(self.beta).add_(p.grad)
            p.data.add_(v, alpha=-self.lr)


class NAG(OptimizerBase):
    """Nesterov 加速梯度：在前瞻点 theta - lr*beta*v 处计算梯度。

    v <- beta*v + grad(theta - lr*beta*v),  theta <- theta - lr*v
    """

    def __init__(self, params, lr, beta=0.9):
        super(NAG, self).__init__(params, lr)
        self.beta = beta
        self.v = [torch.zeros_like(p) for p in self.params]
        self._saved = None

    def pre_gradient(self):
        self._saved = []
        for p, v in zip(self.params, self.v):
            self._saved.append(p.data.clone())
            p.data = p.data - self.lr * self.beta * v

    def post_gradient(self):
        for p, s in zip(self.params, self._saved):
            p.data = s
        self._saved = None

    def step(self):
        for p, v in zip(self.params, self.v):
            v.mul_(self.beta).add_(p.grad)
            p.data.add_(v, alpha=-self.lr)


class Adagrad(OptimizerBase):
    """Adagrad：s <- s + g^2,  theta <- theta - lr*g/(sqrt(s)+eps)"""

    def __init__(self, params, lr, eps=1e-8):
        super(Adagrad, self).__init__(params, lr)
        self.eps = eps
        self.s = [torch.zeros_like(p) for p in self.params]

    def step(self):
        for p, s in zip(self.params, self.s):
            s.addcmul_(p.grad, p.grad, value=1.0)
            p.data.addcdiv_(p.grad, s.sqrt().add_(self.eps), value=-self.lr)


class RMSProp(OptimizerBase):
    """RMSProp：s <- beta*s + (1-beta)*g^2,  theta <- theta - lr*g/(sqrt(s)+eps)"""

    def __init__(self, params, lr, beta=0.9, eps=1e-8):
        super(RMSProp, self).__init__(params, lr)
        self.beta = beta
        self.eps = eps
        self.s = [torch.zeros_like(p) for p in self.params]

    def step(self):
        for p, s in zip(self.params, self.s):
            s.mul_(self.beta).addcmul_(p.grad, p.grad, value=1.0 - self.beta)
            p.data.addcdiv_(p.grad, s.sqrt().add_(self.eps), value=-self.lr)


class Adam(OptimizerBase):
    """Adam：一阶矩与二阶矩的指数滑动平均 + 偏差校正。"""

    def __init__(self, params, lr, betas=(0.9, 0.999), eps=1e-8):
        super(Adam, self).__init__(params, lr)
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]
        self.t = 0

    def step(self):
        self.t += 1
        b1, b2 = self.beta1, self.beta2
        bc1 = 1.0 - b1 ** self.t
        bc2 = 1.0 - b2 ** self.t
        for p, m, v in zip(self.params, self.m, self.v):
            m.mul_(b1).add_(p.grad, alpha=1.0 - b1)
            v.mul_(b2).addcmul_(p.grad, p.grad, value=1.0 - b2)
            m_hat = m / bc1
            v_hat = v / bc2
            p.data.addcdiv_(m_hat, v_hat.sqrt().add_(self.eps), value=-self.lr)


# 名称 -> (构造函数, 说明) 的注册表，供训练脚本统一调用
REGISTRY = {
    "GD": (GD, "全批量梯度下降"),
    "SGD": (SGD, "随机梯度下降"),
    "MiniBatchGD": (MiniBatchGD, "小批量梯度下降"),
    "Momentum": (Momentum, "动量法"),
    "NAG": (NAG, "Nesterov 加速梯度"),
    "Adagrad": (Adagrad, "Adagrad"),
    "RMSProp": (RMSProp, "RMSProp"),
    "Adam": (Adam, "Adam"),
}
