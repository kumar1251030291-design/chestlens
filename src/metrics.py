"""Count the two kinds of mistakes the model can make."""


def count_mistakes(labels, predictions):
    """Compare the true answers with the model's answers.

    Both are lists of 0s and 1s of the same length: 0 = normal, 1 = pneumonia.
    Returns two numbers: missed, false_alarms
    """
    missed = 0  # really pneumonia, but the model said normal
    false_alarms = 0  # really normal, but the model said pneumonia

    for label, prediction in zip(labels, predictions):
        if label == 1 and prediction == 0:
            missed += 1
        if label == 0 and prediction == 1:
            false_alarms += 1

    return missed, false_alarms
