import torch
import matplotlib.pyplot as plt

# Load names dataset
words = open('names.txt', 'r').read().splitlines()

SPECIAL_CHAR = "~"

chars = sorted(list(set(''.join(words))))
stoi = {s:i+1 for i,s in enumerate(chars)}
stoi[SPECIAL_CHAR] = 0
itos = {i:s for s,i in stoi.items()}

VOCAB_SIZE = len(chars) + 1

count_table ={
    "Bigram": torch.zeros((VOCAB_SIZE, VOCAB_SIZE), dtype=torch.int32),
    "Trigram": torch.zeros((VOCAB_SIZE, VOCAB_SIZE, VOCAB_SIZE), dtype=torch.int32),
    "5-gram": torch.zeros((VOCAB_SIZE, VOCAB_SIZE, VOCAB_SIZE, VOCAB_SIZE, VOCAB_SIZE), dtype=torch.int32),
}

SIZE = 0

for word in words:
    w = [SPECIAL_CHAR] + list(word) + [SPECIAL_CHAR]
    SIZE += len(w)
    for ch1, ch2 in zip(w, w[1:]):
        ix1 = stoi[ch1]
        ix2 = stoi[ch2]
        count_table["Bigram"][ix1, ix2] += 1
    for ch1, ch2, ch3 in zip(w, w[1:], w[2:]):
        ix1 = stoi[ch1]
        ix2 = stoi[ch2]
        ix3 = stoi[ch3]
        count_table["Trigram"][ix1, ix2, ix3] += 1
    for ch1, ch2, ch3, ch4, ch5 in zip(w, w[1:], w[2:], w[3:], w[4:]):
        ix1 = stoi[ch1]
        ix2 = stoi[ch2]
        ix3 = stoi[ch3]
        ix4 = stoi[ch4]
        ix5 = stoi[ch5]
        count_table["5-gram"][ix1, ix2, ix3, ix4, ix5] += 1


probs = {}

for gram in count_table:

    p = (count_table[gram]+1).float()
    probs[gram] = p/ p.sum(1, keepdim=True)




bigram_log_likelihood = 0.0
bigram_n = 0

for word in words:
    w = [SPECIAL_CHAR] + list(word) + [SPECIAL_CHAR]
    for ch1, ch2 in zip(w, w[1:]):
        ix1 = stoi[ch1]
        ix2 = stoi[ch2]
        p = probs['Bigram'][ix1, ix2]

        bigram_log_likelihood += torch.log(p)
        bigram_n +=1 

ppl = -bigram_log_likelihood / bigram_n

print(f"Bigram Perplexity: {ppl}")

bigram_log_likelihood = 0.0
bigram_n = 0

for word in words:
    w = [SPECIAL_CHAR] + list(word) + [SPECIAL_CHAR]
    for ch1, ch2, ch3 in zip(w, w[1:], w[2:]):
        ix1 = stoi[ch1]
        ix2 = stoi[ch2]
        ix3 = stoi[ch3]
        p = probs['Trigram'][ix1, ix2, ix3]

        bigram_log_likelihood += torch.log(p)
        bigram_n +=1 

ppl = -bigram_log_likelihood / bigram_n

print(f"Trigram Perplexity: {ppl}")

bigram_log_likelihood = 0.0
bigram_n = 0

for word in words:
    w = [SPECIAL_CHAR] + list(word) + [SPECIAL_CHAR]
    for ch1, ch2, ch3, ch4, ch5 in zip(w, w[1:], w[2:], w[3:], w[4:]):
        ix1 = stoi[ch1]
        ix2 = stoi[ch2]
        ix3 = stoi[ch3]
        ix4 = stoi[ch4]
        ix5 = stoi[ch5]
        p = probs['5-gram'][ix1, ix2, ix3, ix4, ix5]

        bigram_log_likelihood += torch.log(p)
        bigram_n +=1 

ppl = -bigram_log_likelihood / bigram_n

print(f"5-gram Perplexity: {ppl}")

print(SIZE)