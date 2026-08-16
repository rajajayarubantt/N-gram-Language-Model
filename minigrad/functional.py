

def one_hot(tensor, num_classes=-1):
    """
    Pure Python implementation of PyTorch's F.one_hot()

    Args:
        tensor: List of integer class indices.
                Example: [0, 2, 1]

        num_classes: Total number of classes.
                     If -1, infer from the maximum index.

    Returns:
        Nested Python list containing one-hot encoded values.
    """

    # -----------------------------------------
    # 1. Validate input
    # -----------------------------------------

    if not isinstance(tensor, list):
        raise TypeError("tensor must be a Python list")

    if len(tensor) == 0:
        if num_classes == -1:
            return []
        return []

    # Make sure all values are integers
    for value in tensor:
        if not isinstance(value, int):
            raise TypeError(
                f"one_hot expects integer indices, got {type(value).__name__}"
            )

    # -----------------------------------------
    # 2. Infer number of classes
    # -----------------------------------------

    if num_classes == -1:
        num_classes = max(tensor) + 1

    # -----------------------------------------
    # 3. Validate num_classes
    # -----------------------------------------

    if num_classes <= 0:
        raise ValueError("num_classes must be greater than 0")

    # -----------------------------------------
    # 4. Validate class indices
    # -----------------------------------------

    for value in tensor:

        if value < 0:
            raise ValueError(
                f"class index {value} cannot be negative"
            )

        if value >= num_classes:
            raise ValueError(
                f"class index {value} is out of range "
                f"for num_classes={num_classes}"
            )

    # -----------------------------------------
    # 5. Create one-hot vectors
    # -----------------------------------------

    result = []

    for index in tensor:

        vector = [0] * num_classes

        vector[index] = 1

        result.append(vector)

    return result