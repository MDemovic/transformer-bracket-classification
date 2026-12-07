import json
import random
from generatorV2 import (
    generateCorrectSequence,
    generateIncorrectSequence,
    isCorrectSequence,
    allBrackets,
)

random.seed(42)


def makeEasyDataset(path, numberOfExamples=250, longFraction=0.4):
    dataset = []

    for i in range(numberOfExamples):
        useLong = random.random() < longFraction

        if useLong:
            numberOfPairs = random.randint(51, 100)
            randomLength = random.randint(101, 200)
        else:
            numberOfPairs = random.randint(1, 10)
            randomLength = random.randint(1, 20)

        if i < numberOfExamples // 2:
            sequence = generateCorrectSequence(numberOfPairs)
            label = 1
        else:
            while True:
                sequence = "".join(
                    random.choice(allBrackets)
                    for _ in range(randomLength)
                )

                if not isCorrectSequence(sequence):
                    break

            label = 0

        dataset.append({
            "sequence": sequence,
            "label": label
        })

    random.shuffle(dataset)

    with open(path, "w", encoding="utf-8") as file:
        json.dump(dataset, file, indent=2)


def makeHardDataset(path, numberOfExamples=250, longFraction=0.4):
    dataset = []

    for i in range(numberOfExamples):
        useLong = random.random() < longFraction

        if useLong:
            numberOfPairs = random.randint(51, 100)
        else:
            numberOfPairs = random.randint(1, 10)

        if i < numberOfExamples // 2:
            sequence = generateCorrectSequence(numberOfPairs)
            label = 1
        else:
            sequence = generateIncorrectSequence(numberOfPairs)
            label = 0

        dataset.append({
            "sequence": sequence,
            "label": label
        })

    random.shuffle(dataset)

    with open(path, "w", encoding="utf-8") as file:
        json.dump(dataset, file, indent=2)


if __name__ == "__main__":
    makeEasyDataset("easy.json", 500, longFraction=0.4)
    makeHardDataset("hard.json", 500, longFraction=0.4)