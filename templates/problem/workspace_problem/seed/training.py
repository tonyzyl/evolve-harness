from model import predict

RATE = 0.05


def direction(weight, x, target):
    return RATE * (target - predict(weight, x)) * x
