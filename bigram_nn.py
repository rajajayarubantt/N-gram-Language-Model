from minigrad import nn
from minigrad.functional import one_hot
import random


# Load names dataset
words = open('names.txt', 'r').read().splitlines()

# Special chars
SPECIAL_CHAR = "~"

# char pairs preperation

# lookup table
chars = sorted(list(set(''.join(words))))
stoi = {s:i+1 for i,s in enumerate(chars)}
stoi[SPECIAL_CHAR] = 0
itos = {i:s for s,i in stoi.items()}

xs, ys = [], []
for word in words[:5]:
    w = [SPECIAL_CHAR] + list(word) + [SPECIAL_CHAR]
    for ch1, ch2 in zip(w, w[1:]):
        ix1 = stoi[ch1]
        ix2 = stoi[ch2]
        xs.append(ix1)
        ys.append(ix2)

input_dim = 1
output_dim = 27
hidden_dim = 32


model = nn.MLP(input_dim, [hidden_dim, hidden_dim, output_dim])

STEPS = 100
LEARNING_RATE = 0.05

optimizer = nn.AdamW(
    model.parameters(),
    lr=0.05,
    beta1=0.9,
    beta2=0.999
)

_losses = []

best_loss = float("inf")
patience = 10
patience_counter = 0

for step in range(STEPS):

    # forward pass
    ypred = [model([x]) for x in xs]

    losses = []
    
    for y, probs in zip(ys, ypred):
        losses.append(-probs[y].log())

    loss = sum(losses) / len(losses)
    
    _losses.append(loss.data)

    if loss.data < best_loss:
        best_loss = loss.data
        patience_counter = 0
    else:
        patience_counter += 1

    if patience_counter >= patience:
        print("Early stopping!")
        break

    # zero grad
    optimizer.zero_grad()

    # backward pass
    loss.backward()

    optimizer.step()

    print(f"step: {step} | loss: {loss.data}")

for y, probs in zip(ys, ypred):
    probabilities = [p.data for p in probs]
    predicted_class = probabilities.index(max(probabilities))

    print(
        f"y: {y} | "
        f"predicted: {predicted_class}"
    )
