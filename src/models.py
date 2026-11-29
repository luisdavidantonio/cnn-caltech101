import torch.nn as nn

CHANNELS = {1: [128], 3: [32, 64, 128]}


class SilhouetteCNN(nn.Module):
    """[Conv3x3(same) -> (BN) -> ReLU|Sigmoid -> MaxPool2x2] x NB -> Flatten -> (Dropout) -> Linear.

    The network outputs raw logits; the Softmax output layer and categorical
    cross-entropy cost are applied jointly by nn.CrossEntropyLoss
    (LogSoftmax + NLLLoss) for numerical stability.
    """

    def __init__(self, nb, activation, use_bn=False, dropout_p=0.0, num_classes=101,
                 init="default"):
        super().__init__()
        if activation not in ("relu", "sigmoid"):
            raise ValueError(activation)
        layers, in_ch, size = [], 1, 28
        for out_ch in CHANNELS[nb]:
            layers.append(nn.Conv2d(in_ch, out_ch, 3, stride=1, padding=1, bias=not use_bn))
            if use_bn:
                layers.append(nn.BatchNorm2d(out_ch))
            layers.append(nn.ReLU(inplace=True) if activation == "relu" else nn.Sigmoid())
            layers.append(nn.MaxPool2d(2, 2))
            in_ch, size = out_ch, size // 2
        self.features = nn.Sequential(*layers)
        self.flat_dim = in_ch * size * size
        head = [nn.Flatten()]
        if dropout_p > 0.0:
            head.append(nn.Dropout(dropout_p))
        head.append(nn.Linear(self.flat_dim, num_classes))
        self.classifier = nn.Sequential(*head)
        if init == "glorot":
            self.apply(_glorot)
        elif init != "default":
            raise ValueError(init)

    def forward(self, x):
        return self.classifier(self.features(x))


def _glorot(m):
    """MATLAB's default for convolution2dLayer/fullyConnectedLayer: Glorot-uniform weights, zero bias."""
    if isinstance(m, (nn.Conv2d, nn.Linear)):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
