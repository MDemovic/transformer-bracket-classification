import random
import numpy as np


bracketPairs = {
    "(": ")",
    "[": "]",
    "{": "}",
}

openingBrackets = list(bracketPairs.keys())
closingBrackets = list(bracketPairs.values())
allBrackets = openingBrackets + closingBrackets


def isCorrectSequence(seq):
    stack = []

    for ch in seq:
        if ch in openingBrackets:
            stack.append(ch)

        elif ch in closingBrackets:
            if not stack:
                return False

            lastOpening = stack.pop()

            if bracketPairs[lastOpening] != ch:
                return False

    return len(stack) == 0


def generateCorrectSequence(numPairs):
    if numPairs == 0:
        return ""

    insidePairs = random.randint(0, numPairs - 1)
    afterPairs = numPairs - 1 - insidePairs

    opening = random.choice(openingBrackets)
    closing = bracketPairs[opening]

    inside = generateCorrectSequence(insidePairs)
    after = generateCorrectSequence(afterPairs)

    return opening + inside + closing + after


def generateIncorrectSequence(numPairs):
    while True:
        seq = generateCorrectSequence(numPairs)

        if len(seq) == 0:
            continue

        index = random.randint(0, len(seq) - 1)
        original = seq[index]

        replacements = [
            bracket for bracket in allBrackets
            if bracket != original
        ]

        replacement = random.choice(replacements)
        seq = seq[:index] + replacement + seq[index + 1:]

        if not isCorrectSequence(seq):
            return seq


vocab = {
    "PAD": 0,
    "(": 1,
    ")": 2,
    "[": 3,
    "]": 4,
    "{": 5,
    "}": 6,
    "CLS": 7,
}


def encodeSequence(seq):
    ids = [vocab["CLS"]]
    ids += [vocab[ch] for ch in seq]
    return np.array(ids, dtype=np.int64)