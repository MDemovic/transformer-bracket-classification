import json
import torch
from sklearn.metrics import roc_auc_score

from generatorV2 import encodeSequence, vocab
from model import createModel


def loadDataset(paths):
    dataset = []

    for path in paths:
        with open(path, "r", encoding="utf-8") as file:
            dataset.extend(json.load(file))

    return dataset


def predictProbability(model, sequence, device):
    x = torch.tensor(
        encodeSequence(sequence),
        dtype=torch.long
    ).unsqueeze(0).to(device)

    paddingMask = x == vocab["PAD"]

    with torch.no_grad():
        output = model(x, paddingMask=paddingMask)
        probabilities = torch.softmax(output, dim=1)

    return probabilities[0, 1].item()


def evaluateDataset(model, dataset, device):
    trueLabels = []
    predictedLabels = []
    predictedProbabilities = []

    for example in dataset:
        sequence = example["sequence"]
        trueLabel = example["label"]

        probability = predictProbability(model, sequence, device)
        predictedLabel = 1 if probability >= 0.5 else 0

        trueLabels.append(trueLabel)
        predictedLabels.append(predictedLabel)
        predictedProbabilities.append(probability)

    correct = sum(
        int(predictedLabel == trueLabel)
        for predictedLabel, trueLabel in zip(predictedLabels, trueLabels)
    )

    accuracy = correct / len(dataset)

    if len(set(trueLabels)) == 2:
        auc = roc_auc_score(trueLabels, predictedProbabilities)
    else:
        auc = float("nan")

    return {
        "count": len(dataset),
        "accuracy": accuracy,
        "auc": auc,
        "minProbability": min(predictedProbabilities),
        "maxProbability": max(predictedProbabilities),
        "avgProbability": sum(predictedProbabilities) / len(predictedProbabilities),
    }


def splitByLength(dataset):
    groups = {
        "all": dataset,
        "short": [],
        "medium": [],
        "long": [],
    }

    for example in dataset:
        sequenceLength = len(example["sequence"])

        if sequenceLength <= 40:
            groups["short"].append(example)
        elif sequenceLength <= 100:
            groups["medium"].append(example)
        else:
            groups["long"].append(example)

    return groups


def countParameters(model):
    return sum(parameter.numel() for parameter in model.parameters())


def printResult(name, result):
    print(f"{name}:")
    print(f"  total    : {result['count']}")
    print(f"  accuracy : {result['accuracy']:.4f}")
    print(f"  AUC      : {result['auc']:.4f}")
    print(f"  min prob : {result['minProbability']:.4f}")
    print(f"  max prob : {result['maxProbability']:.4f}")
    print(f"  avg prob : {result['avgProbability']:.4f}")
    print()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = createModel().to(device)
    model.load_state_dict(torch.load("model.pt", map_location=device))
    model.eval()

    dataset = loadDataset(["easy.json", "hard.json"])
    groups = splitByLength(dataset)

    print("\n" + "=" * 50)
    print(f"Parameters: {countParameters(model)}")
    print("=" * 50)

    for name, examples in groups.items():
        if len(examples) == 0:
            continue

        result = evaluateDataset(model, examples, device)
        printResult(name, result)


if __name__ == "__main__":
    main()