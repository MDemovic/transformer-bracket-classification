import torch
import matplotlib.pyplot as plt

from generatorV2 import encodeSequence, isCorrectSequence, vocab
from model import createModel


def inspectAttention(model, sequence, device, topK=3):
    model.eval()

    x = torch.tensor(
        encodeSequence(sequence),
        dtype=torch.long
    ).unsqueeze(0).to(device)

    paddingMask = x == vocab["PAD"]

    with torch.no_grad():
        output = model(x, paddingMask=paddingMask)
        prediction = output.argmax(dim=1).item()

    attention = model.getLastAttention()

    attention = attention[0].cpu().numpy()

    tokens = ["CLS"] + list(sequence)
    numberOfHeads = attention.shape[0]

    print("=" * 80)
    print("sequence:", sequence)
    print("true label:", int(isCorrectSequence(sequence)))
    print("prediction:", prediction)
    print("number of heads:", numberOfHeads)
    print()

    for headIndex in range(numberOfHeads):
        print("-" * 80)
        print(f"HEAD {headIndex}")
        print("-" * 80)

        headAttention = attention[headIndex]

        for i, token in enumerate(tokens):
            row = headAttention[i]
            topIndices = row.argsort()[-topK:][::-1]

            lookedAt = []

            for j in topIndices:
                lookedAt.append(
                    f"pos {j} '{tokens[j]}' weight={row[j]:.3f}"
                )

            print(
                f"pos {i} '{token}' looks most at: "
                + ", ".join(lookedAt)
            )

        print()

    fig, axes = plt.subplots(
        1,
        numberOfHeads,
        figsize=(7 * numberOfHeads, 6),
        squeeze=False
    )

    for headIndex in range(numberOfHeads):
        ax = axes[0, headIndex]
        headAttention = attention[headIndex]

        image = ax.imshow(headAttention)

        ax.set_xticks(range(len(tokens)))
        ax.set_yticks(range(len(tokens)))

        ax.set_xticklabels(tokens, fontsize=11)
        ax.set_yticklabels(tokens, fontsize=11)

        ax.set_xlabel("Token being looked at", fontsize=12)
        ax.set_ylabel("Token doing the looking", fontsize=12)

        ax.set_title(f"Head {headIndex}", fontsize=14)

        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(
        f"Sequence: {sequence} | true={int(isCorrectSequence(sequence))}, pred={prediction}",
        fontsize=16
    )

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    model = createModel().to(device)
    model.load_state_dict(torch.load("model.pt", map_location=device))
    model.eval()

    examples = [
        "([{][]}))(){]}]",
    ]

    for sequence in examples:
        inspectAttention(
            model=model,
            sequence=sequence,
            device=device,
            topK=3,
        )