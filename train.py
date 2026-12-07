import random
import numpy as np
import torch
import torch.nn as nn

from generatorV2 import generateCorrectSequence, generateIncorrectSequence, encodeSequence, vocab
from model import createModel


random.seed(42)
np.random.seed(42)
torch.manual_seed(42)


def makeBatch(batchSize, minPairs, maxPairs):
    sequences = []
    labels = []

    for _ in range(batchSize):
        numberOfPairs = random.randint(minPairs, maxPairs)

        if random.random() < 0.5:
            sequence = generateCorrectSequence(numberOfPairs)
            label = 1
        else:
            sequence = generateIncorrectSequence(numberOfPairs)
            label = 0

        sequences.append(encodeSequence(sequence))
        labels.append(label)

    maxLength = max(len(sequence) for sequence in sequences)

    x = torch.zeros(batchSize, maxLength, dtype=torch.long)
    y = torch.tensor(labels, dtype=torch.long)

    for i, sequence in enumerate(sequences):
        x[i, :len(sequence)] = torch.tensor(sequence, dtype=torch.long)

    return x, y


def calculateAccuracy(output, y):
    predictions = output.argmax(dim=1)
    return (predictions == y).float().mean().item()


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    model = createModel().to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    lossFunction = nn.CrossEntropyLoss()

    batchSize = 64
    trainingSteps = 7500

    for step in range(1, trainingSteps + 1):
        x, y = makeBatch(
            batchSize=batchSize,
            minPairs=1,
            maxPairs=20,
        )

        x = x.to(device)
        y = y.to(device)

        paddingMask = x == vocab["PAD"]

        output = model(x, paddingMask=paddingMask)
        loss = lossFunction(output, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % 100 == 0:
            accuracy = calculateAccuracy(output, y)
            print(f"step {step:04d} | loss {loss.item():.4f} | accuracy {accuracy:.4f}")

    torch.save(model.state_dict(), "model.pt")
    print("saved model to model.pt")


if __name__ == "__main__":
    train()