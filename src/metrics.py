"""Count the two kinds of mistakes the model can make."""


def count_mistakes(labels, predictions):
    """Compare the true answers with the model's answers.

    Both are lists of 0s and 1s of the same length: 0 = normal, 1 = pneumonia.
    Returns two numbers: missed, false_alarms
    """
    missed = 0  # really pneumonia, but the model said normal
    false_alarms = 0  # really normal, but the model said pneumonia

    for label, prediction in zip(labels, predictions):
        # YOUR TURN: replace "pass" with two if statements.
        # Hint 1: a missed case has label 1 and prediction 0.
        # Hint 2: "missed += 1" adds one to missed.
        pass

    return missed, false_alarms
