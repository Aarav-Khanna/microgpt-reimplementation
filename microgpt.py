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
EOS = '<EOS>'
uniquechars.append(BOS)
uniquechars.append(EOS)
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
head_dim = d // heads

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

#total_parms = sum(len(v) * len(v[0]) for v in state_dict.values())
params = [v[i][j] for v in state_dict.values() for i in range(len(v)) for j in range(len(v[i]))]
print("Total parameters:", len(params))

def linear(x, w): # Assumes x is a 1d vector, computes x * wT (w * x), similar to PyTorch nn.Linear
    output = []
    for row in w:
        curr = 0
        for i in range(len(x)):
            curr += row[i] * x[i]
        output.append(curr)
    return output

def transpose(m):
    return [[row[j] for row in m] for j in range(len(m[0]))]

def softmax(logits):
    maxval = max(i.value for i in logits)
    exps = [(i - maxval).exp() for i in logits]
    total = sum(exps)
    return [exp / total for exp in exps]

def rmsnorm(x):
    size = (sum([i * i for i in x])/len(x) + 1e-5)**0.5
    return [i / size for i in x]

def gpt(token_id: int, pos_id: int, keys: list, values: list):
    curr_token_emb = state_dict['token_emb'][token_id]
    curr_pos_emb = state_dict['pos_emb'][pos_id]
    x = [curr_token_emb[i] + curr_pos_emb[i] for i in range(len(curr_token_emb))]
    x = rmsnorm(x)

    for layer in range(n):
        x_residual = x
        x = rmsnorm(x)
        curr_q = linear(x, state_dict[f'layer_{layer}.Q'])
        curr_k = linear(x, state_dict[f'layer_{layer}.K'])
        curr_v = linear(x, state_dict[f'layer_{layer}.V'])
        keys[layer].append(curr_k)
        values[layer].append(curr_v)
        x_attn = []
        for head in range(heads):
            head_index = head * head_dim
            q_h = curr_q[head_index:head_index+head_dim]
            k_h = [ki[head_index:head_index+head_dim] for ki in keys[layer]]
            v_h = [vi[head_index:head_index+head_dim] for vi in values[layer]]
            head_out = linear(q_h, k_h)
            head_out = [i / head_dim ** 0.5 for i in head_out]
            head_out = softmax(head_out)
            head_out = linear(head_out, transpose(v_h))
            x_attn.extend(head_out)
        x = linear(x_attn, state_dict[f'layer_{layer}.O'])
        x = [x[i] + x_residual[i] for i in range(len(x))]
        x_residual = x
        x = rmsnorm(x)
        x = linear(x, state_dict[f'layer_{layer}.mlp_fc1'])
        x = [i.relu() for i in x]
        x = linear(x, state_dict[f'layer_{layer}.mlp_fc2'])
        x = [x[i] + x_residual[i] for i in range(len(x))]

    output = linear(x, state_dict['token_emb']) # Reusing token embedding matrix as output head
    return output

lr = 0.01
beta1 = 0.85
beta2 = 0.99 # both needed for adam
eps = 1e-8
m = [0.0] * len(params)
v = [0.0] * len(params)
training_steps = len(documents)

for step in range(training_steps):
    doc = documents[step]
    token_ids = [uniquechars.index(BOS)] + [uniquechars.index(c) for c in doc] + [uniquechars.index(EOS)]
    seq_len = min(block_size, len(token_ids) - 1)
    keys = [[] for _ in range(n)]
    values = [[] for _ in range(n)]
    losses = []
    for i in range(seq_len):
        token_id = token_ids[i]
        target_id = token_ids[i + 1]
        logits = gpt(token_id, i, keys, values)
        probs = softmax(logits)
        loss = -probs[target_id].log()
        losses.append(loss)
    avg_loss = sum(losses) * (1 / seq_len)
    avg_loss.backward() #All the gradients are now computed and stored in the .grad attribute of each parameter

    lr_t = lr * (1 - step / training_steps) # linear decay of learning rate
    for i, p in enumerate(params):
        m[i] = beta1 * m[i] + (1 - beta1) * p.grad
        v[i] = beta2 * v[i] + (1 - beta2) * (p.grad ** 2)
        m_hat = m[i] / (1 - beta1 ** (step + 1))
        v_hat = v[i] / (1 - beta2 ** (step + 1))
        p.value -= lr_t * m_hat / (v_hat ** 0.5 + eps)
        p.grad = 0.0 # Reset the gradient after the update

    if step % 100 == 0:
        print(f"Step {step}/{training_steps}, Loss: {avg_loss.value:.4f}")

# Inference!
temp = 0.5
print("Generating names:")
for _ in range(20):
    keys = [[] for _ in range(n)]
    values = [[] for _ in range(n)]
    token_id = uniquechars.index(BOS)
    curr_name = ''
    for pos_id in range(block_size):
        logits = gpt(token_id, pos_id, keys, values)
        logits = [l / temp for l in logits]
        probs = softmax(logits)
        output_token = random.choices(range(len(uniquechars)), weights = [p.value for p in probs])[0]
        output_char = uniquechars[output_token]
        if output_char == EOS:
            break
        curr_name += output_char
        token_id = output_token
    print(curr_name)

