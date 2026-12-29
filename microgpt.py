import os
import math
import random
import urllib.request

nameslink = 'https://raw.githubusercontent.com/karpathy/makemore/988aa59/names.txt'
urllib.request.urlretrieve(nameslink, 'names.txt')
documents = [line.strip() for line in open('names.txt', 'r') if line.strip()]
random.shuffle(documents)
print("Total documents:", len(documents))

print("First 10 documents:")
for i, doc in enumerate(documents[:10]):
    print(f"  {i+1}. {doc}")

uniquechars = sorted(list(set(''.join(documents))))
BOS = '<BOS>'
uniquechars.append(BOS)
print("Unique Chars:", len(uniquechars))

for i in documents:
    if i.lower() == 'aarav':
        print("Found 'Aarav'!")
        break

class Value:
    __slots__ = ('value', 'grad', 'children', 'local_grad')

    def __init__(self, value: float, children: tuple = (), local_grad: tuple = ()):
        self.value = value
        self.grad = 0.0
        self.children = children
        self.local_grad = local_grad

    def __add__(self, other):
        if not isinstance(other, Value):
            other = Value(other, (), ())
        return Value(self.value + other.value, (self, other), (1.0, 1.0))

    def __mul__(self, other):
        if not isinstance(other, Value):
            other = Value(other, (), ())
        return Value(self.value * other.value, (self, other), (other.value, self.value))

    def __pow__(self, other): # we don't require other to be a Value here for simplicity with the gradients and cause we don't learn exponents anywhere
        assert isinstance(other, (int, float)), "Exponent must be an int or float"
        return Value(self.value ** other, (self, ), (other * (self.value ** (other - 1)), ))

    def log(self):
        return Value(math.log(self.value), (self, ), (1 / self.value, ))

    def exp(self):
        return Value(math.exp(self.value), (self, ), (math.exp(self.value), ))

    def relu(self):
        return Value(max(0, self.value), (self, ), (float(self.value > 0), ))

    def __neg__(self): return self * -1
    def __radd__(self, other): return self + other
    def __sub__(self, other): return self + (-other)
    def __rsub__(self, other): return other + (-self)
    def __rmul__(self, other): return self * other
    def __truediv__(self, other): return self * other**-1
    def __rtruediv__(self, other): return other * self**-1

    def backward(self):
        visited = set()
        ordering = []
        def build_ordering(node):
            if node not in visited:
                visited.add(node)
                for child in node.children:
                    build_ordering(child)
                ordering.append(node)
        build_ordering(self)

        self.grad = 1.0
        for node in reversed(ordering):
            for c in range(len(node.children)):
                node.children[c].grad += node.grad * node.local_grad[c]
        
n = 1
d = 16
block_size = 16
heads = 4

def init_matrix(rows, cols):
    matrix = []
    for i in range(rows):
        row = [Value(random.gauss(0, 0.05)) for a in range(cols)]
        matrix.append(row)
    return matrix

state_dict = {
    'token_emb': init_matrix(len(uniquechars), d),
    'pos_emb': init_matrix(block_size, d),
}

# I skip the output head cause I plan to reuse the token embedding matrix as the output head to reduce params as GPT-2 did

for i in range(n):
    state_dict[f'layer_{i}.Q'] = init_matrix(d, d)
    state_dict[f'layer_{i}.K'] = init_matrix(d, d)
    state_dict[f'layer_{i}.V'] = init_matrix(d, d)
    state_dict[f'layer_{i}.O'] = init_matrix(d, d)
    state_dict[f'layer_{i}.mlp_fc1'] = init_matrix(4*d, d)
    state_dict[f'layer_{i}.mlp_fc2'] = init_matrix(d, d*4)

total_parms = sum(len(v) * len(v[0]) for v in state_dict.values())
print("Total parameters:", total_parms)

