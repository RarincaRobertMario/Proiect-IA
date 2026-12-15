import numpy as np

HIDDEN_LAYERS = (64, 32)


def make_layer_sizes(n_features):
    return [n_features, *HIDDEN_LAYERS, 1]


def parameter_count(sizes):
    return sum(
        sizes[i] * sizes[i + 1] + sizes[i + 1]
        for i in range(len(sizes) - 1)
    )


def unpack(theta, sizes):
    layers = []
    pos = 0

    for n_in, n_out in zip(sizes[:-1], sizes[1:]):
        n_weights = n_in * n_out

        W = theta[pos:pos + n_weights].reshape(n_in, n_out)
        pos += n_weights

        b = theta[pos:pos + n_out]
        pos += n_out

        layers.append((W, b))

    if pos != theta.size:
        raise ValueError("Vectorul individului nu corespunde arhitecturii MLP.")

    return layers


def initialize_individual(sizes, rng):
    parts = []

    for layer_index, (n_in, n_out) in enumerate(
        zip(sizes[:-1], sizes[1:])
    ):
        is_output = layer_index == len(sizes) - 2

        if is_output:
            limit = np.sqrt(1.0 / n_in)
            W = rng.uniform(-limit, limit, size=(n_in, n_out))
        else:
            std = np.sqrt(2.0 / n_in)
            W = rng.normal(0.0, std, size=(n_in, n_out))

        b = np.zeros(n_out, dtype=float)
        parts.extend([W.ravel(), b])

    return np.concatenate(parts)


def forward(theta, X, sizes):
    a = np.asarray(X, dtype=float)
    layers = unpack(theta, sizes)

    for W, b in layers[:-1]:
        a = np.maximum(0.0, a @ W + b)

    W, b = layers[-1]
    z = np.clip(a @ W + b, -30.0, 30.0)
    probabilities = 1.0 / (1.0 + np.exp(-z))

    return probabilities.ravel()


def binary_cross_entropy(y_true, probabilities):
    eps = 1e-7
    p = np.clip(probabilities, eps, 1.0 - eps)
    y = np.asarray(y_true, dtype=float)

    return float(-np.mean(
        y * np.log(p) + (1.0 - y) * np.log(1.0 - p)
    ))
