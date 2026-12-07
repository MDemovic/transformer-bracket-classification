import torch
import torch.nn as nn


class TransformerLayer(nn.Module):
    def __init__(self, modelSize, numberOfHeads):
        super().__init__()

        self.numberOfHeads = numberOfHeads

        self.attention = nn.MultiheadAttention(
            embed_dim=modelSize,
            num_heads=numberOfHeads,
            batch_first=True,
        )

        self.norm1 = nn.LayerNorm(modelSize)
        self.norm2 = nn.LayerNorm(modelSize)

        self.feedForward = nn.Sequential(
            nn.Linear(modelSize, 4 * modelSize),
            nn.ReLU(),
            nn.Linear(4 * modelSize, modelSize),
        )

        self.lastAttentionWeights = None

        slopes = torch.tensor([
            1 / (2 ** (i + 1))
            for i in range(numberOfHeads)
        ])

        self.register_buffer("alibiSlopes", slopes)

    def createAlibiMask(self, batchSize, sequenceLength, device):
        positions = torch.arange(sequenceLength, device=device)

        distances = positions.unsqueeze(0) - positions.unsqueeze(1)
        distances = distances.abs().float()

        alibiMask = -distances.unsqueeze(0) * self.alibiSlopes.view(-1, 1, 1)

        alibiMask = alibiMask.repeat(batchSize, 1, 1)

        return alibiMask

    def forward(self, x, paddingMask=None):
        batchSize, sequenceLength, _ = x.shape

        alibiMask = self.createAlibiMask(
            batchSize=batchSize,
            sequenceLength=sequenceLength,
            device=x.device,
        )

        if paddingMask is not None:
            paddingMask = paddingMask.float()
            paddingMask = paddingMask.masked_fill(paddingMask == 1, float("-inf"))

        attentionOutput, attentionWeights = self.attention(
            x, x, x,
            attn_mask=alibiMask,
            key_padding_mask=paddingMask,
            need_weights=True,
            average_attn_weights=False,
        )

        self.lastAttentionWeights = attentionWeights.detach()

        x = self.norm1(x + attentionOutput)

        feedForwardOutput = self.feedForward(x)
        x = self.norm2(x + feedForwardOutput)

        return x


class TransformerClassifier(nn.Module):
    def __init__(self, vocabSize, modelSize, numberOfHeads, numberOfLayers, numberOfClasses):
        super().__init__()

        self.embedding = nn.Embedding(vocabSize, modelSize)

        self.layers = nn.ModuleList([
            TransformerLayer(modelSize, numberOfHeads)
            for _ in range(numberOfLayers)
        ])

        self.classifier = nn.Linear(modelSize, numberOfClasses)

    def forward(self, x, paddingMask=None):
        x = self.embedding(x)

        for layer in self.layers:
            x = layer(x, paddingMask=paddingMask)

        clsOutput = x[:, 0, :]
        output = self.classifier(clsOutput)

        return output

    def getLastAttention(self):
        return self.layers[-1].lastAttentionWeights


def createModel():
    return TransformerClassifier(
        vocabSize=8,
        modelSize=32,
        numberOfHeads=2,
        numberOfLayers=3,
        numberOfClasses=2,
    )