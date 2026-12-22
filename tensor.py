import numpy as np
class Tensor :

    def __init__(self,data,requires_grad=False,children=(),op='',label=''):
        self.data = np.asarray(data,dtype=np.float32)
        self.requires_grad = requires_grad 
        self.prev = set(children)
        self.op = op
        self.grad = (
            np.zeros_like(self.data)
            if self.requires_grad
            else None
        )
        self._backward = lambda : None
        self.label = label

    def __matmul__(self, other):
        if not isinstance(other, Tensor):
            other = Tensor(other)
        if self.data.shape[-1] != other.data.shape[-2]:
            raise ValueError("Incompatible shapes for matrix multiplication")
        out = Tensor(self.data @ other.data,self.requires_grad or other.requires_grad,children=(self,other),op='@')
        

        def _backward():
            if self.requires_grad :
                grad_self = out.grad @ other.data.T
                self.grad += self.unbroadcast(grad_self,self.shape)

            if other.requires_grad :
                grad_other = self.data.T @ out.grad
                other.grad += self.unbroadcast(grad_other,other.shape)  
        out._backward = _backward
        return out
    
    def __add__(self, other):
        if not isinstance(other,Tensor) :
            other = Tensor(other)
        out = Tensor(self.data+other.data, self.requires_grad or other.requires_grad, children=(self,other),op='+')
        

        def _backward():
            if self.requires_grad :
                self.grad += self.unbroadcast(out.grad,self.shape)
            if other.requires_grad :
                other.grad += self.unbroadcast(out.grad,other.shape)
        out._backward = _backward
        return out

    def __sub__(self, other):
        if not isinstance(other,Tensor) :
            other = Tensor(other)
        out = Tensor(self.data-other.data, self.requires_grad or other.requires_grad, children=(self,other),op='-')
        
        
        def _backward():
            if self.requires_grad :
                self.grad += self.unbroadcast(out.grad,self.shape)
            if other.requires_grad :
                other.grad += self.unbroadcast(-out.grad,other.shape)
        out._backward = _backward
        return out

    def __mul__(self, other):

        other = other if isinstance(other, Tensor) else Tensor(other)

        out = Tensor(self.data * other.data,requires_grad=self.requires_grad or other.requires_grad,children=(self, other),op='*')

        def _backward():

            if self.requires_grad:
                self.grad += self.unbroadcast(out.grad * other.data,self.data.shape)
            if other.requires_grad:
                other.grad += self.unbroadcast(out.grad * self.data,other.data.shape)
        out._backward = _backward
        return out

    def __repr__(self) -> str:
        ##return f"Tensor(data={self.data})"
        return f"Tensor {self.label}"

    def unbroadcast(self,grad,original_shape):
        # this is to remove leading dimensions
        while grad.ndim > len(original_shape):
            grad = grad.sum(axis=0)

        # this is for array whose dimension were 1 originally before broadcasting
        for axis , size in enumerate(original_shape):
            if size == 1 and grad.shape[axis] != 1 :
                grad = grad.sum(axis = axis,keepdims = True)

        return grad

    def __pow__(self, other):
        assert isinstance(other,(int,float)) , "only scalar values supported"
        out = Tensor(np.pow(self.data,other),(self,),op='^')

        def _backward():
            if self.requires_grad :
                self.grad += (other * self.data**(other - 1)) * out.grad

        out._backward = _backward

        return out

    def __truediv__(self, other):
        other = other if isinstance(other,Tensor) else Tensor(other)
        return self * other ** -1

    def __rtruediv__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        return other * (self ** -1)
    
    def sum(self, axis=None, keepdims=False):
        out = Tensor(self.data.sum(axis=axis, keepdims=keepdims),requires_grad=self.requires_grad,children=(self,),op='sum')
        def _backward(): 
            if self.requires_grad:
                grad = out.grad
                if axis is not None and not keepdims:
                    grad = np.expand_dims(grad, axis=axis)
                grad = np.broadcast_to(grad, self.shape)
                self.grad += grad.astype(np.float32)
        out._backward = _backward
        return out

    

    def backward(self):
        topo = []
        visited = set()
        def build(v):
            if v not in visited :
                visited.add(v)
                for child in v.prev :
                    build(child)
                topo.append(v)
        build(self)
        topo.reverse()
        self.grad = np.ones_like(self.data)

        for node in topo :
            node._backward()

    @property
    def shape(self):
        return self.data.shape

a = Tensor([[2, 3],
            [4, 5]], requires_grad=True)

b = Tensor([[1, 2]], requires_grad=True)

c = a ** 2
d = a * b
e = c + d
f = e / 2
g = f.sum()

g.backward()

print(g.grad)
print(f.grad)
print(e.grad)
print(d.grad)
print(c.grad)
print(b.grad)
print(a.grad)
