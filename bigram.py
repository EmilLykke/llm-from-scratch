import torch
import torch.nn as nn
from torch.nn import functional as F

# hyperparameters
batch_size = 32  # the independent sequences we will process in parallel
block_size = 8  # the maximum context length for predictions
max_iters = 10000  # the itterations for the optimizations
eval_interval = 300  # every x iters we normalize the loss
learning_rate = 1e-3  # This is a good leaning rate as well. for smaller models like this we could get away with bigger learning rate

device = "cuda" if torch.cuda.is_available() else "cpu"
eval_iters = 200
# ------------

torch.manual_seed(1337)

# wget https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
with open("input.txt", "r", encoding="utf-8") as f:
    text = f.read()

# here are all the unique characters that occur in this text
chars = sorted(list(set(text)))
vocab_size = len(chars)

# string to integer
stoi = {ch: i for i, ch in enumerate(chars)}

# integer to string
itos = {i: ch for i, ch in enumerate(chars)}

# takes the string and converts using lookup table
encode = lambda s: [stoi[c] for c in s]

# takes the list of integers and decodes to characters and then concats to string
decode = lambda l: "".join([itos[i] for i in l])

# Train and test splits
data = torch.tensor(encode(text), dtype=torch.long)

n = int(0.9 * len(data))  # first 90% will be train, rest val

train_data = data[:n]
val_data = data[n:]


def get_batch(split):
    data = train_data if split == "train" else val_data

    # here we pick out "chunks" of the data
    # So we create batch_size amount of offsets
    # So ix is 4 numbers randomly generated between 0 and len(data)-block_size
    ix = torch.randint(len(data) - block_size, (batch_size,))

    # train
    # So we take for all the offsets the part of the text, and then we stack them up in order to
    # perform actions on them in parralel
    x = torch.stack([data[i : i + block_size] for i in ix])

    # target
    # same here just startin from i+1 becuase they are the targets
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])

    # Essentially we will get out 32 examples from the 4 samples of bactch_size 8

    x, y = x.to(device), y.to(device)

    return x, y


# this tells pytorch that we can save a lot of memory becuase we are
# not going to do backpropagation here, so it does not have to store previous
# weights in the memory
@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out


# Bigram... Class is a Subclass of nn.Module
# NOTE: we are only using the last char (1 char) to predict the next
# This means that the actual generate function dosn't really make sense becuase we
# feed the whole context into the model but only use the last to predict the next char.
# This is simply to generalize the `generate` function so we can use it in the future without
# only selecting the last char. But becuase it is Bigram then it only uses 1 prev context to predict
class BigramLanguageModel(nn.Module):

    def __init__(self, vocab_size):
        super().__init__()

        # Each toekn directly reads off the logits for the next token from a lookup table
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):

        # idx and targets are both (B,T) tensor of integors
        # B = batch
        # T = time
        # C = channel

        # this is (B,T,C)
        # So what the token_embedding_table returns is a new tensor which
        # in our case has batch = 4, time = 8, channel = vocab_size = 65
        # This is where we pass the context batches.
        logits = self.token_embedding_table(idx)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape

            # so basically the cross entropy function would accept the logits if we had them in order (B,C,T)
            # but we have them in B, T, C. So what we do is that we take the 4x8 rows and just put them in a long strip after each other
            # with 65 values for each. Before we had them in 4 blocks of 8 rows with 65 values. now we just have 1 block with 32 rows with 65 values
            logits = logits.view(B * T, C)

            # The targets should also be 32 instead of 4 x 8.
            targets = targets.view(B * T)

            # cross entropy loss measures the how far the models predicted probabilities
            # are from the true labels.

            # basically we measure the quality of the logits (our predictions)
            # with respect to the targets (the actual correct value)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        # idx is (B, T) again. An array of indices in the current context

        for _ in range(max_new_tokens):
            # get the predictions
            # This self(idx) will end up going to the forward function in the class
            logits, loss = self(idx)

            # focus only on the last time step
            # this becoms (B, C)
            logits = logits[:, -1, :]
            #  apply softmax to get probabilities
            probs = F.softmax(logits, dim=-1)

            # we sample from the distribution
            # this has size (B, 1)
            idx_next = torch.multinomial(probs, num_samples=1)

            # we append the sampled index to the running sequence
            # this has size (B, T+1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx


model = BigramLanguageModel(vocab_size)
m = model.to(device)

# create a PyTorch optimizer
# AdamW is a good optimzer
optimizer = torch.optim.AdamW(m.parameters(), lr=learning_rate)

for it in range(max_iters):

    # every once in a while evaluate the loss on train and val sets
    if it % eval_interval == 0:
        losses = estimate_loss()
        print(
            f"step {it}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}"
        )

    # we get a sample batch of the data
    xb, yb = get_batch("train")

    # we evaluate the loss
    logits, loss = m(xb, yb)

    # we are zeroing out all the gradients from prev step
    optimizer.zero_grad(set_to_none=True)

    # we get the gradients for all the params
    loss.backward()

    # we use those gradients to update the parameters
    optimizer.step()

# we start out with the [[0]] context
context = torch.zeros((1, 1), dtype=torch.long, device=device)

# we generate new tokens from the initial context and then only based
# on the last token in the context every time
print(decode(m.generate(context, max_new_tokens=500)[0].tolist()))
